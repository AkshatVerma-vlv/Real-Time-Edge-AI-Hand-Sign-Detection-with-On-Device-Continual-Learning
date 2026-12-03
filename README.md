# Real-Time Edge AI Hand Sign Detection with On-Device Continual Learning
![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks_API-0097A7)

A 100% local, zero-cloud hand sign detection and classification system built for Edge AI. It uses a two-stage landmark pipeline to detect hand gestures in real time on a standard 720p webcam and includes an interactive dataset builder that lets users add new signs and retrain the model on-device in seconds using CUDA.

## Key Features
* **Two-Stage Detection Pipeline:** Combines Google's MediaPipe Hand Landmarker (BlazePalm SSD + 21-point 3D keypoint regression) with a custom PyTorch MLP classifier.
* **Translation & Scale Invariant:** Normalizes all 21 $(x, y, z)$ landmarks relative to the wrist and scales them to $[-1, 1]$, so signs work at any position or distance from the camera.
* **On-Device Continual Learning:** Add, overwrite, or delete signs directly from the terminal via `add_sign.py` with automatic CUDA retraining.
* **Flicker-Free Live Inference:** Uses a 10-frame majority-vote smoothing buffer (`collections.deque`) and an 80% confidence threshold for stable real-time predictions.

## Architecture
```text
Webcam (720p) → OpenCV (BGR → RGB) → MediaPipe Hand Landmarker (21 3D Keypoints)
      ↓
Wrist-Relative Normalization (63 Features)
      ↓
Custom PyTorch MLP (63 → 128 → 64 → N Classes) on CUDA
      ↓
10-Frame Majority Vote + Bounding Box Overlay
