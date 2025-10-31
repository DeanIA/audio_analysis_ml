# Gunshot Audio Classification Pipeline

## Overview
This project detects and classifies **gunshot sounds** in video footage using open-source audio models.  
It converts raw videos to audio, trains a classifier, and outputs timestamped detections for each file.

---

## Pipeline

### 1. Convert Videos to Audio
- Extracts mono 16 kHz `.mp3` files from `.mp4`, `.mov`, etc. using **FFmpeg**  
- Parallelized with Python’s `ThreadPoolExecutor`

### 2. Build Labeled Dataset
- Filenames like `ak_001.mp3` define class labels (`"ak"`, `"m4"`, etc.)  
- Builds a Hugging Face `Dataset` with `Audio` and `ClassLabel` features  
- Exports a JSON manifest of `{ "audio": path, "label": label }`

### 3. Train Model
- Fine-tunes a Transformer (`AutoModelForAudioClassification`) on the weapon classes  
- Tracks **accuracy** and **weighted F1**  
- Uses early stopping and saves the best checkpoint automatically

### 4. Run Inference
- Performs **sliding-window** scanning on long clips (e.g., 5 s window / 2 s hop)  
- Records timestamps where gunshot classes appear  
- Outputs structured JSON results:

```json
{
  "clip.wav": [
    {
      "timestamp": "6.0s",
      "predictions": [
        {"label": "ak", "score": 0.93},
        {"label": "m4", "score": 0.03}
      ]
    }
  ]
}