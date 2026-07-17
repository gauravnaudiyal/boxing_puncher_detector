# Boxing Punch Detector 🥊👀

A computer vision side project that detects a fighter's **stance** and classifies whether a movement is a **punch candidate** using **MediaPipe** and **OpenCV**. Inspired by [Jabbr](https://jabbr.io).

## Overview

This project uses pose estimation via MediaPipe to track a boxer's body landmarks in real-time. It analyses joint positions and motion to:
1. Identify the fighter's stance (orthodox or southpaw)
2. Detect whether a movement qualifies as a punch attempt

Great at the intersection of two passions: **computer vision** and **boxing**.

## Features

- 🧘 **Stance Detection** — Classifies orthodox vs. southpaw based on body orientation
- 🥊 **Punch Candidate Detection** — Detects arm extension patterns consistent with punching
- 🎥 **Real-Time Processing** — Works on live webcam feed or pre-recorded video
- 📊 **Pose Landmark Visualisation** — Overlay of MediaPipe skeleton on the video feed

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| MediaPipe | Pose estimation & landmark detection |
| OpenCV | Video capture and frame processing |
| NumPy | Numerical operations |

## Getting Started

1. Clone the repo:
   ```bash
   git clone https://github.com/gauravnaudiyal/boxing_puncher_detector.git
   cd boxing_puncher_detector
   ```
2. Install dependencies:
   ```bash
   pip install mediapipe opencv-python numpy
   ```
3. Run the detector:
   ```bash
   python main.py
   ```
4. Stand in front of your webcam and throw some punches!

## How It Works

1. **Pose Estimation** — MediaPipe Pose extracts 33 body landmarks per frame
2. **Stance Classification** — Foot and shoulder positions determine stance orientation
3. **Punch Detection** — Wrist velocity and elbow extension angles flag punch candidates

## Inspiration

Inspired by **Jabbr**, an AI boxing training tool. This is a personal exploration of how CV can be applied to combat sports training and analysis.

---

*Developed by [Gaurav Naudiyal](https://github.com/gauravnaudiyal) — MSc Computer Science, Trinity College Dublin*
