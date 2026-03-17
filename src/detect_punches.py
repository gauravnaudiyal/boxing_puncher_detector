import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

INPUT_VIDEO = "input/padwork.mp4"
OUTPUT_VIDEO = "output/padwork_candidates.mp4"
OUTPUT_CSV = "output/punch_candidates.csv"
MODEL_PATH = "models/pose_landmarker.task"

CROP_LEFT_RATIO = 0.35
SOUTHPAW = True

os.makedirs("output", exist_ok=True)

def dist(a, b):
    return float(np.linalg.norm(a - b))

def angle_deg(a, b, c):
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom == 0:
        return 0.0
    cosang = np.dot(ba, bc) / denom
    cosang = np.clip(cosang, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def to_px_from_crop(lm, crop_w, crop_h, offset_x, offset_y):
    return np.array(
        [lm.x * crop_w + offset_x, lm.y * crop_h + offset_y],
        dtype=np.float32
    )

def safe_visibility(*vals):
    vals = [v for v in vals if v is not None]
    return float(min(vals)) if vals else 0.0

POSE_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]

cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    raise FileNotFoundError(f"Could not open input video: {INPUT_VIDEO}")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30.0

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

crop_x1 = int(width * CROP_LEFT_RATIO)
crop_y1 = 0
crop_x2 = width
crop_y2 = height
crop_w = crop_x2 - crop_x1
crop_h = crop_y2 - crop_y1

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

BaseOptions = python.BaseOptions
PoseLandmarker = vision.PoseLandmarker
PoseLandmarkerOptions = vision.PoseLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

left_ext_hist = deque(maxlen=8)
right_ext_hist = deque(maxlen=8)
left_delta_hist = deque(maxlen=5)
right_delta_hist = deque(maxlen=5)
left_delta_smooth_hist = deque(maxlen=3)
right_delta_smooth_hist = deque(maxlen=3)


rows = []
frame_idx = 0

with PoseLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop)
        timestamp_ms = int((frame_idx / fps) * 1000)

        detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

        label = "No candidate"
        label_color = (0, 0, 255)

        row = {
            "frame_idx": frame_idx,
            "time_sec": round(frame_idx / fps, 3),
            "pose_detected": 0,
            "left_extension": np.nan,
            "right_extension": np.nan,
            "left_delta": np.nan,
            "right_delta": np.nan,
            "left_delta_smooth": np.nan,
            "right_delta_smooth": np.nan,
            "left_rise": np.nan,
            "right_rise": np.nan,
            "left_elbow_angle": np.nan,
            "right_elbow_angle": np.nan,
            "left_vis": np.nan,
            "right_vis": np.nan,
            "shoulder_width": np.nan,
            "hip_width": np.nan,
            "left_wrist_to_right_wrist": np.nan,
            "candidate_left": 0,
            "candidate_right": 0,
            "candidate_punch": 0
        }

        cv2.rectangle(frame, (crop_x1, crop_y1), (crop_x2, crop_y2), (80, 80, 80), 2)

        if detection_result.pose_landmarks:
            landmarks = detection_result.pose_landmarks[0]
            row["pose_detected"] = 1

            left_shoulder_lm = landmarks[11]
            right_shoulder_lm = landmarks[12]
            left_elbow_lm = landmarks[13]
            right_elbow_lm = landmarks[14]
            left_wrist_lm = landmarks[15]
            right_wrist_lm = landmarks[16]
            left_hip_lm = landmarks[23]
            right_hip_lm = landmarks[24]

            left_shoulder = to_px_from_crop(left_shoulder_lm, crop_w, crop_h, crop_x1, crop_y1)
            right_shoulder = to_px_from_crop(right_shoulder_lm, crop_w, crop_h, crop_x1, crop_y1)
            left_elbow = to_px_from_crop(left_elbow_lm, crop_w, crop_h, crop_x1, crop_y1)
            right_elbow = to_px_from_crop(right_elbow_lm, crop_w, crop_h, crop_x1, crop_y1)
            left_wrist = to_px_from_crop(left_wrist_lm, crop_w, crop_h, crop_x1, crop_y1)
            right_wrist = to_px_from_crop(right_wrist_lm, crop_w, crop_h, crop_x1, crop_y1)
            left_hip = to_px_from_crop(left_hip_lm, crop_w, crop_h, crop_x1, crop_y1)
            right_hip = to_px_from_crop(right_hip_lm, crop_w, crop_h, crop_x1, crop_y1)

            left_extension = dist(left_wrist, left_shoulder)
            right_extension = dist(right_wrist, right_shoulder)

            left_ext_hist.append(left_extension)
            right_ext_hist.append(right_extension)

            left_delta = 0.0
            right_delta = 0.0

            if len(left_ext_hist) >= 4:
                left_baseline = np.mean(list(left_ext_hist)[:4])
                left_delta = left_extension - left_baseline

            if len(right_ext_hist) >= 4:
                right_baseline = np.mean(list(right_ext_hist)[:4])
                right_delta = right_extension - right_baseline

            left_delta_hist.append(left_delta)
            right_delta_hist.append(right_delta)

            left_delta_smooth = float(np.mean(left_delta_hist)) if len(left_delta_hist) > 0 else 0.0
            right_delta_smooth = float(np.mean(right_delta_hist)) if len(right_delta_hist) > 0 else 0.0

            left_delta_smooth_hist.append(left_delta_smooth)
            right_delta_smooth_hist.append(right_delta_smooth)

            left_rise = 0.0
            right_rise = 0.0

            if len(left_delta_smooth_hist) >= 2:
                left_rise = left_delta_smooth_hist[-1] - left_delta_smooth_hist[-2]

            if len(right_delta_smooth_hist) >= 2:
                right_rise = right_delta_smooth_hist[-1] - right_delta_smooth_hist[-2]


            left_elbow_angle = angle_deg(left_shoulder, left_elbow, left_wrist)
            right_elbow_angle = angle_deg(right_shoulder, right_elbow, right_wrist)

            left_vis = safe_visibility(left_wrist_lm.visibility, left_elbow_lm.visibility, left_shoulder_lm.visibility)
            right_vis = safe_visibility(right_wrist_lm.visibility, right_elbow_lm.visibility, right_shoulder_lm.visibility)

            shoulder_width = dist(left_shoulder, right_shoulder)
            hip_width = dist(left_hip, right_hip)
            wrist_distance = dist(left_wrist, right_wrist)

            candidate_left = int(
                left_vis > 0.15 and
                left_rise > right_rise and
                (
                    (left_delta_smooth > 5 and left_rise > 1.0 and left_elbow_angle > 85) or
                    (left_delta > 10 and left_rise > 3.0 and left_elbow_angle > 80)
                )
            )

            candidate_right = int(
                right_vis > 0.18 and
                right_rise > left_rise and
                (
                    (right_delta_smooth > 6 and right_rise > 1.0 and right_elbow_angle > 95) or
                    (right_delta > 8 and right_rise > 3.0 and right_elbow_angle > 95)
                )
            )

            candidate_punch = int(candidate_left or candidate_right)


            row.update({
                "left_extension": round(left_extension, 3),
                "right_extension": round(right_extension, 3),
                "left_delta": round(left_delta, 3),
                "right_delta": round(right_delta, 3),
                "left_delta_smooth": round(left_delta_smooth, 3),
                "right_delta_smooth": round(right_delta_smooth, 3),
                "left_rise": round(left_rise, 3),
                "right_rise": round(right_rise, 3),
                "left_elbow_angle": round(left_elbow_angle, 3),
                "right_elbow_angle": round(right_elbow_angle, 3),
                "left_vis": round(left_vis, 3),
                "right_vis": round(right_vis, 3),
                "shoulder_width": round(shoulder_width, 3),
                "hip_width": round(hip_width, 3),
                "left_wrist_to_right_wrist": round(wrist_distance, 3),
                "candidate_left": candidate_left,
                "candidate_right": candidate_right,
                "candidate_punch": candidate_punch
            })


            if candidate_punch:
                label = "Punch candidate"
                label_color = (0, 255, 0)

            points = []
            for lm in landmarks:
                x = int(np.clip(lm.x * crop_w + crop_x1, 0, width - 1))
                y = int(np.clip(lm.y * crop_h + crop_y1, 0, height - 1))
                points.append((x, y))

            for a, b in POSE_CONNECTIONS:
                cv2.line(frame, points[a], points[b], (0, 255, 255), 2)

            for idx in [11, 12, 13, 14, 15, 16]:
                cv2.circle(frame, points[idx], 5, (255, 0, 0), -1)

            cv2.putText(frame, f"L ext: {row['left_extension']}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"R ext: {row['right_extension']}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"L d_s: {row['left_delta_smooth']}", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"R d_s: {row['right_delta_smooth']}", (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"L rise: {row['left_rise']}", (20, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)
            cv2.putText(frame, f"R rise: {row['right_rise']}", (20, 190),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)
            cv2.putText(frame, f"L elbow: {row['left_elbow_angle']}", (20, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"R elbow: {row['right_elbow_angle']}", (20, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"L vis: {row['left_vis']}", (20, 280),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"R vis: {row['right_vis']}", (20, 310),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        rows.append(row)

        cv2.putText(frame, label, (20, 360),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, label_color, 3)

        stance_text = "Southpaw" if SOUTHPAW else "Orthodox"
        cv2.putText(frame, f"Stance: {stance_text}", (20, 400),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 255, 200), 2)

        out.write(frame)
        cv2.imshow("Punch Candidate Extraction", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

cap.release()
out.release()
cv2.destroyAllWindows()

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False, float_format="%.3f")

print(f"Saved video: {OUTPUT_VIDEO}")
print(f"Saved csv: {OUTPUT_CSV}")
print(f"Frames processed: {len(df)}")
print(f"Candidate frames: {int(df['candidate_punch'].fillna(0).sum())}")
