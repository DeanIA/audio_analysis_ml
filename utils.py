import os
import sys
import json
import glob
import ffmpeg
import evaluate
import librosa
import numpy as np
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, as_completed
from datasets import Audio, Dataset, ClassLabel, load_dataset, load_from_disk
from transformers import (
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
)
######## Convert to audio 

VIDEO_EXTENSIONS = [
    ".mp4", ".mov", ".avi", ".mkv", ".flv", ".wmv", ".webm",
    ".mpeg", ".mpg", ".m4v", ".3gp", ".3g2", ".mts", ".m2ts",
    ".ts", ".ogv", ".divx", ".vob", ".rm", ".rmvb", ".asf"
]

def convert_video_to_mp3(file_paths):
    """
    Worker function to convert a single video file to MP3.
    Takes a tuple (input_path, output_path).
    """
    input_path, output_path = file_paths
    try:
        (
            ffmpeg
            .input(input_path)
            .output(output_path,
                    acodec='pcm_s16le',
                    ar='16000', # sample rate 
                    ac=1,       # number of channels 
                    format='wav')       
            .run(
                    overwrite_output=True,
                    capture_stdout=True,
                    capture_stderr=True)
        )
        return f"Successfully converted {os.path.basename(input_path)}"
    except ffmpeg.Error as e:
        return f"ERROR converting {os.path.basename(input_path)}: {e.stderr.decode()}"

def batch_convert_parallel(input_dir, output_dir, workers):
    """
    Converts all .mp4 and .mov files in a directory in parallel using
    a pool of CPU workers.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Create a list of all conversion tasks
    tasks = []
    for filename in os.listdir(input_dir):
        if filename.lower().endswith((tuple(VIDEO_EXTENSIONS))):
            input_file = os.path.join(input_dir, filename)
            output_file = os.path.join(output_dir, Path(filename).stem + ".mp3")
            tasks.append((input_file, output_file))
        else: 
            continue

    if not tasks:
        print(f"No files found in '{input_dir}'.")
        return

    print(f"Found {len(tasks)} videos. Starting conversion with {workers} parallel workers...")

    # Use ThreadPoolExecutor to run tasks in parallel
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Submit all tasks to the pool
        futures = [executor.submit(convert_video_to_mp3, task) for task in tasks]
        
        # Process results as they complete
        for future in as_completed(futures):
            print(future.result())

    print("Batch conversion complete.")


######## Detection utils 

def infer_file(file_path, pipe, targets, window_s, hop_s):
    """Sliding-window inference on one audio file using provided pipeline, targets, and durations."""
    audio, sr = librosa.load(file_path, sr=None)
    win_n, hop_n = int(window_s * sr), int(hop_s * sr)

    matches = []
    for start in range(0, len(audio) - win_n + 1, hop_n):
        chunk = audio[start : start + win_n]
        preds = pipe(chunk, sampling_rate=sr, top_k=5)
        labels = {p["label"] for p in preds}
        if labels & targets:
            matches.append(f"{start/sr:.1f}s")

    return {os.path.basename(file_path): matches}

def infer_directory(src_dir, pipe, targets, window_s, hop_s, out_path="results.json"):
    """Run inference on all .mp3/.wav files in a directory with provided pipeline, targets, and durations."""
    results = []
    for fname in os.listdir(src_dir):
        if not (fname.endswith(".mp3") or fname.endswith(".wav")):
            continue
        full_path = os.path.join(src_dir, fname)
        result = infer_file(full_path, pipe, targets, window_s, hop_s)
        results.append(result)
        print(f"filename: {fname}: {result}")
    with open(out_path, "w") as out:
        json.dump(results, out, indent=2)
    return results



###### Train Classifier

def build_audio_dataset(audio_dir, out_path, ext=".mp3", sampling_rate=16_000):
    # 1. Gather file paths and labels
    paths = sorted(glob.glob(os.path.join(audio_dir, f"*{ext}")))
    filepaths, labels = [], []
    for p in paths:
        filepaths.append(p)
        name = os.path.basename(p)
        labels.append(name.split("_", 1)[0])  # prefix before first "_"

    # 2. Compute label set
    unique_labels = sorted(set(labels))
    label_feature = ClassLabel(names=unique_labels)

    # 3. Build dataset
    ds = Dataset.from_dict({"audio_filepath": filepaths, "label": labels})

    # 4. Build and dump mapping BEFORE casting
    mapping = []
    for fp, lab in zip(filepaths, labels):
        mapping.append({"audio": fp, "label": lab})

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(mapping, f, indent=2)
    print(f"Wrote {len(mapping)} entries to {out_path}")

    # 5. Cast columns after dumping
    ds = ds.cast_column("audio_filepath", Audio(sampling_rate=sampling_rate))
    ds = ds.cast_column("label", label_feature)
    ds = ds.rename_column("audio_filepath", "audio")

    return ds, unique_labels


def inspect_class_distribution(mapping_path):
    with open(mapping_path) as f:
        mapping = json.load(f)  # flat list

    labels = [m["label"] for m in mapping]
    counts = Counter(labels)

    print("Examples per class:")
    for label, count in counts.items():
        print(f"{label}: {count}")

    plt.figure(figsize=(8, 4))
    plt.bar(counts.keys(), counts.values(), color="skyblue")
    plt.xticks(rotation=45, ha="right")
    plt.title("Examples per Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


def load_audio_dataset(json_path, sampling_rate=16_000):
    with open(json_path) as f:
        mapping = json.load(f)  # flat list

    class_names = sorted({m["label"] for m in mapping})
    ds = Dataset.from_list(mapping)
    ds = ds.cast_column("audio", Audio(sampling_rate=sampling_rate))
    ds = ds.cast_column("label", ClassLabel(names=class_names))
    return ds, class_names

def split_dataset(ds, test_size=0.1, seed=18):
    split = ds.train_test_split(test_size=test_size, seed=seed)
    return split["train"], split["test"]

def train_model(train_ds, test_ds, class_names, model_path, output_dir,
                num_epochs=5, batch_size=18, lr=3e-5):
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
    model = AutoModelForAudioClassification.from_pretrained(
        model_path,
        num_labels=len(class_names),
        ignore_mismatched_sizes=True
    )

    def preprocess_function(examples):
        audio_arrays = [x["array"] for x in examples["audio"]]
        feats = feature_extractor(
            audio_arrays,
            sampling_rate=16_000,
            padding=True,
            truncation=True,
            return_tensors="np"
        )
        feats["labels"] = examples["label"]
        return feats

    train_ds = train_ds.map(preprocess_function, batched=True, remove_columns=["audio", "label"])
    test_ds  = test_ds.map(preprocess_function,  batched=True, remove_columns=["audio", "label"])
    train_ds.set_format(type="torch", columns=["input_values", "labels"])
    test_ds.set_format(type="torch", columns=["input_values", "labels"])

    accuracy = evaluate.load("accuracy")
    f1       = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy.compute(predictions=preds, references=labels)
        f1m = f1.compute(predictions=preds, references=labels, average="weighted")
        return {**acc, **f1m}

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=num_epochs,
        learning_rate=lr,
        logging_steps=50,
        logging_dir=f"{output_dir}/logs",
        report_to=["tensorboard"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=feature_extractor,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()
    return trainer.state.best_model_checkpoint

###### Classify 

def load_timestamps(ts_path):
    with open(ts_path, "r") as f:
        ts_list = json.load(f)  # list of { "file": [t0, t1, …] } dicts
    rows = []
    for entry in ts_list:
        for fname, times in entry.items():
            for t_str in times:
                rows.append({"file": fname, "timestamp": t_str})
    return Dataset.from_list(rows)

def add_slices(ds, src_dir, window_s=5, num_proc=1):
    def load_slice(example):
        t0 = float(example["timestamp"].rstrip("s"))
        full_path = os.path.join(src_dir, example["file"])
        audio, sr = librosa.load(full_path, sr=None)
        start = int(t0 * sr)
        end   = start + int(window_s * sr)
        slice_arr = audio[start:end]
        return {"array": slice_arr, "sampling_rate": sr}
    return ds.map(load_slice, batched=False, num_proc=num_proc)

def infer_batch(batch, pipe, id2label, top_k):
    arrays = [np.asarray(a) for a in batch["array"]]
    sampling_rates = [int(sr) for sr in batch["sampling_rate"]]

    preds_batch = pipe(
        arrays,
        sampling_rate=sampling_rates,
        top_k=top_k,
        batch_size=len(arrays),
    )

    formatted = []
    for preds in preds_batch:
        converted = []
        for pred in preds:
            label_idx = int(pred["label"].split("_")[-1])
            label_name = id2label.get(label_idx, pred["label"])
            converted.append({
                "label": label_name,
                "score": round(pred["score"], 3)
            })
        formatted.append(converted)

    return {"predictions": formatted}


def run_inference(ds, pipe, class_names, top_k=3, batch_size=32):
    # support both list and ClassLabel
    label_list = class_names.names if hasattr(class_names, "names") else class_names
    id2label = {i: name for i, name in enumerate(label_list)}

    remove_cols = [c for c in ["array", "sampling_rate"] if c in ds.column_names]

    ds_out = ds.map(
        lambda batch: infer_batch(batch, pipe, id2label, top_k),
        batched=True,
        batch_size=batch_size,
        remove_columns=remove_cols,
    )

    return ds_out


def group_and_save(ds, out_path):
    grouped = {}
    for ex in ds:
        fn = ex["file"]
        grouped.setdefault(fn, []).append({
            "timestamp":   ex["timestamp"],
            "predictions": ex["predictions"]
        })
    with open(out_path, "w") as f:
        json.dump(grouped, f, indent=2)
    print("Done", out_path)

def reload_dataset(path):
    return load_from_disk(path)