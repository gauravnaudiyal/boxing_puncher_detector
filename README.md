# Boxing Punch Detector

A side project that detects a fighter's stance and figures out whether a movement is a punch candidate, using MediaPipe and OpenCV. I train boxing and wanted to see if I could build something like Jabbr from scratch, just to understand how it works under the hood.

It runs on a live webcam feed or pre-recorded video and draws the pose skeleton over the frame in real time.

## How it works

MediaPipe Pose extracts 33 body landmarks per frame. From those landmarks, the code works out the fighter's stance based on foot and shoulder orientation, then watches the wrist velocity and elbow extension angle to flag movements that look like punches.

It is not perfect, but it is surprisingly decent for a weekend project.

## Features

- Stance detection: orthodox vs southpaw based on body position
- Punch candidate detection based on arm extension patterns
- Real-time processing on webcam or video file
- Pose landmark overlay drawn on the video feed

## Built with

- Python 3
- MediaPipe
- OpenCV
- NumPy

## Running it

```bash
git clone https://github.com/gauravnaudiyal/boxing_puncher_detector.git
cd boxing_puncher_detector
pip install mediapipe opencv-python numpy
python main.py
```

Stand in front of your webcam, get into a stance, and start throwing punches.

Inspired by Jabbr. Developed by Gaurav Naudiyal.
