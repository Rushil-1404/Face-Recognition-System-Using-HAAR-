# 👁️ Face Analytics System v2

A **production-ready, modular real-time face analytics application** supporting face detection, recognition, expression analysis, liveness checking, and face tracking — all from a single webcam feed.

---

## 🌟 Features

| Feature | Backends |
|---------|----------|
| **Face Detection** | Haar Cascade (fast/CPU), YuNet (accurate/OpenCV DNN) |
| **Face Recognition** | LBPH (classical, fast), Embedding + cosine similarity (deep) |
| **Expression Analysis** | FER library (`happy`, `sad`, `angry`, `fear`, `surprise`, `neutral`, `disgust`), DeepFace (optional) |
| **Liveness Detection** | Simple Laplacian-variance heuristic (pluggable interface) |
| **Face Tracking** | Centroid tracker (persistent IDs across frames, reduces inference cost) |
| **Event Logging** | Structured CSV logs (timestamp, identity, confidence, expression, liveness) |
| **Configuration** | YAML presets: `default`, `fast`, `accurate` |

---

## 📁 Project Structure

```text
Face-Recognition-System-Using-HAAR-/
├── app/
│   ├── main.py              # CLI entrypoint
│   ├── config.py            # YAML config loader with deep-merge
│   ├── pipeline.py          # Full processing pipeline
│   └── utils/
│       ├── fps.py           # Smoothed FPS counter
│       ├── drawing.py       # Frame overlay utilities
│       └── logger.py        # CSV event logger
│
├── core/
│   ├── detection/           # HaarDetector, YuNetDetector
│   ├── recognition/         # LBPHRecognizer, EmbeddingRecognizer
│   ├── expression/          # FERExpressionAnalyzer, DeepFaceExpressionAnalyzer
│   ├── liveness/            # SimpleLiveness (pluggable)
│   ├── tracking/            # CentroidTracker
│   └── matching/            # cosine_similarity, euclidean_distance, HOG embedder
│
├── configs/
│   ├── default.yaml         # Default configuration
│   ├── fast.yaml            # Speed-optimized preset
│   └── accurate.yaml        # Accuracy-optimized preset
│
├── data/
│   ├── raw/                 # Enrolled face images (name/img.jpg)
│   ├── processed/           # Preprocessed crops
│   ├── embeddings/          # Saved embedding galleries
│   └── models/              # Saved LBPH models
│
├── scripts/
│   ├── enroll_person.py     # Enroll a new person from webcam or images
│   ├── build_embeddings.py  # Train and save recognizer model
│   └── evaluate_recognition.py
│
├── tests/                   # 38 pytest tests for all core modules
├── face_detect.py           # Original detection script (preserved)
├── requirements.txt
└── .github/workflows/ci.yml
```

---

## 🛠 Quick Start

### 1. Install dependencies

```bash
pip install opencv-contrib-python numpy pyyaml scikit-learn imutils

# For expression analysis (recommended)
pip install fer tensorflow

# For DeepFace expression backend (optional, heavier)
pip install deepface

# For MediaPipe (optional)
pip install mediapipe
```

### 2. Enroll faces

```bash
# Capture 30 samples from webcam
python scripts/enroll_person.py --name "Alice" --source 0 --num_samples 30

# Or enroll from an existing folder of photos
python scripts/enroll_person.py --name "Bob" --images_dir /path/to/bob_photos
```

### 3. Build the recognition model

```bash
# Train LBPH model (default)
python scripts/build_embeddings.py --backend lbph

# Or train embedding-based model
python scripts/build_embeddings.py --backend embedding
```

### 4. Run the app

```bash
# Default: webcam + Haar detection + LBPH recognition + FER expression
python -m app.main

# Fast preset (no expression analysis)
python -m app.main --config configs/fast.yaml

# Accurate preset (YuNet + embedding recognition)
python -m app.main --config configs/accurate.yaml

# Override backends on the fly
python -m app.main --backend-det yunet --backend-rec embedding --backend-expr deepface

# Process a video file and save output
python -m app.main --src /path/to/video.mp4 --save output.mp4

# Enable liveness check
python -m app.main --liveness
```

Press **ESC** or **Q** to quit.

---

## ⚙️ Configuration

Edit `configs/default.yaml` to customize behavior:

```yaml
camera:
  source: 0          # Webcam index or video file path
  width: 1280
  height: 720

detection:
  backend: "haar"    # haar | yunet
  min_confidence: 0.6

recognition:
  backend: "lbph"    # lbph | embedding
  threshold: 0.55    # Cosine sim threshold (embedding) or LBPH distance
  model_path: "data/models/lbph_model.yml"

expression:
  enabled: true
  backend: "fer"     # fer | deepface
  min_confidence: 0.4

liveness:
  enabled: false
  backend: "simple"

tracking:
  enabled: true
  max_disappeared: 30

logging:
  save_events: true
  file: "data/events.csv"

display:
  show_fps: true
  show_confidence: true
  show_expression: true
  show_liveness: false
```

---

## 🔌 Architecture

```
  Webcam/Video Frame
       |
       v
  +-----------+     +-------------+
  |  Detector |---->|   Tracker   | (centroid IDs)
  +-----------+     +------+------+
  (Haar/YuNet)             |
                           v
              +------------------+
              |  Face Crop ROI   |
              +----+--------+----+
                   |        |
           +-------+        +--------+
           v                         v
    +--------------+    +-------------------+
    |  Recognizer  |    | Expression Analyzer|
    | (LBPH/Embed) |    |  (FER/DeepFace)   |
    +------+-------+    +--------+----------+
           |                     |
           +-----------+---------+
                       v
              +----------------+
              | Frame Overlay  | (draw_face_overlay)
              +-------+--------+
                      |
             +--------v-------+
             |  Event Logger  | (CSV)
             +----------------+
```

---

## 🧪 Running Tests

```bash
pip install pytest
pytest tests/ -v
```

Expected: **38 tests pass**.

---

## 📊 Event Logs

Recognition events are saved to `data/events.csv`:

```csv
timestamp,identity,confidence,expression,expression_score,liveness
2024-01-15T10:23:45,Alice,0.8732,happy,0.7200,live
2024-01-15T10:23:46,Bob,0.9100,neutral,0.6500,
```

---

## 🔧 Adding a New Backend

### New detector:
1. Create `core/detection/my_detector.py` implementing `BaseDetector`
2. Add to `core/detection/__init__.py` `build_detector()` factory

### New recognizer:
1. Create `core/recognition/my_recognizer.py` implementing `BaseRecognizer`
2. Add to `core/recognition/__init__.py` `build_recognizer()` factory

### New expression analyzer:
1. Create `core/expression/my_expression.py` implementing `BaseExpression`
2. Add to `core/expression/__init__.py` `build_expression_analyzer()` factory

---

## 🐞 Troubleshooting

| Issue | Fix |
|-------|-----|
| `cv2.face not found` | Install `opencv-contrib-python` instead of `opencv-python` |
| `FER import error` | `pip install fer tensorflow` |
| `YuNet not available` | Provide `face_detection_yunet_2023mar.onnx` model file, or use `--backend-det haar` |
| App starts but no recognition | Run `scripts/enroll_person.py` and `scripts/build_embeddings.py` first |
| Low FPS | Use `--config configs/fast.yaml` or `--no-expression` |
| TensorFlow warnings | Set `TF_CPP_MIN_LOG_LEVEL=3` in environment |

---

## 🗺 Roadmap

- [ ] GPU acceleration (ONNX Runtime / OpenVINO)
- [ ] Multi-camera support
- [ ] Web dashboard (Streamlit/FastAPI)
- [ ] Attendance system with check-in/out
- [ ] Proper anti-spoofing model (3D depth / IR texture)
- [ ] Encrypted embedding storage

---

## 📜 Legacy

The original `face_detect.py` is preserved and still works:

```bash
python face_detect.py video --backend haar
python face_detect.py eval --backend haar --eval_dir ./samples
```
