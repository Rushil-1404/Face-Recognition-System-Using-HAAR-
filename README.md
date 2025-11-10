# 👁️ Unified Face Detection Demo & Evaluator

This repository provides a **single, unified interface** for running and evaluating face detection using multiple backends:

- **Haar Cascade (OpenCV)** – fast, lightweight, CPU-friendly  
- **dlib CNN** – more robust, slower on CPU (GPU recommended), uses `mmod_human_face_detector.dat`  
- **MediaPipe** – modern, fast, accurate face detection

The script supports:

- Real-time/video **face detection & visualization**
- **Quantitative evaluation** on folders of labeled images
- **Evaluation on WIDER FACE** validation split using the official ground-truth format

---

## 📦 Features

- Plug-and-play backends:
  - `haar`
  - `dlib`
  - `mediapipe`
- Unified CLI for:
  - `video` – detect faces in webcam or video file
  - `eval` – evaluate detectors against ground truth
- IOU-based evaluation for detection quality
- Support for:
  - Simple `image + .txt` GT format (`x y w h` per line)
  - Official **WIDER FACE** validation annotations

---

## 🛠 Requirements

Install Python 3.x and the required libraries.

Minimal setup (adjust based on which backend you use):

```bash
pip install opencv-python
