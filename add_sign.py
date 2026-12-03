import csv
import os
import subprocess
import sys
import time
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

CSV_FILE = "dataset.csv"
SAMPLES_PER_SIGN = 200

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

def ensure_csv():
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, mode="w", newline="") as f:
            header = ["label"] + [f"f{i}" for i in range(63)]
            csv.writer(f).writerow(header)

def show_dataset_summary():
    ensure_csv()
    df = pd.read_csv(CSV_FILE)
    if df.empty:
        print("\nCurrent Dataset: (empty)")
        return []
    counts = df["label"].value_counts()
    print("\n--- Current Dataset ---")
    for label, count in counts.items():
        print(f"  {label}: {count} samples")
    print(f"Total: {len(df)} samples across {len(counts)} signs")
    return counts.index.tolist()

def delete_sign(sign_name):
    df = pd.read_csv(CSV_FILE)
    if sign_name not in df["label"].values:
        print(f"Sign '{sign_name}' not found.")
        return False
    df = df[df["label"] != sign_name]
    df.to_csv(CSV_FILE, index=False)
    print(f"Deleted all samples for '{sign_name}'.")
    return True

def normalize_landmarks(hand_lms):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms])
    relative = coords - coords[0]
    flat = relative.flatten()
    max_val = np.max(np.abs(flat))
    if max_val > 0:
        flat = flat / max_val
    return flat.tolist()

def record_sign(landmarker, sign_name):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    samples = []
    recording = False
    last_ts = 0

    print(f"\nCamera opened for '{sign_name}'.")
    print("Controls: SPACE = start/pause | 'q' = cancel")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now_ms = int(time.time() * 1000)
        timestamp_ms = max(last_ts + 1, now_ms)
        last_ts = timestamp_ms

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            hand_lms = result.hand_landmarks[0]
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
            for x, y in pts:
                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

            if recording and len(samples) < SAMPLES_PER_SIGN:
                samples.append([sign_name] + normalize_landmarks(hand_lms))

        status = "RECORDING" if recording else "PAUSED (Press SPACE)"
        color = (0, 255, 0) if recording else (0, 165, 255)
        cv2.putText(
            frame,
            f"Sign: {sign_name} | Samples: {len(samples)}/{SAMPLES_PER_SIGN}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )
        cv2.putText(frame, status, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.imshow("Dataset Builder", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            recording = not recording
        elif key == ord("q") or len(samples) >= SAMPLES_PER_SIGN:
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(samples) == SAMPLES_PER_SIGN:
        with open(CSV_FILE, mode="a", newline="") as f:
            csv.writer(f).writerows(samples)
        print(f"Saved {SAMPLES_PER_SIGN} samples for '{sign_name}'.")
        return True
    else:
        print(f"Cancelled '{sign_name}' ({len(samples)} samples discarded).")
        return False

def main():
    base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    dataset_modified = False

    try:
        while True:
            existing_signs = show_dataset_summary()
            choice = input(
                "\nEnter new sign name (or 'delete' to remove a sign, 'done' to train & exit): "
            ).strip()

            if not choice:
                continue

            if choice.lower() == "done":
                break

            if choice.lower() == "delete":
                target = input("Enter exact sign name to delete: ").strip()
                if delete_sign(target):
                    dataset_modified = True
                continue

            if choice in existing_signs:
                action = input(
                    f"'{choice}' already exists. Type 'a' to add more samples, 'o' to overwrite, or 'c' to cancel: "
                ).strip().lower()
                if action == "o":
                    delete_sign(choice)
                elif action != "a":
                    continue

            if record_sign(landmarker, choice):
                dataset_modified = True
    finally:
        landmarker.close()

    if dataset_modified:
        print("\nUpdating model on CUDA...")
        subprocess.run([sys.executable, "train_model.py"], check=True)
        print("\nModel updated! Run 'python inference.py' to test your new signs.")
    else:
        print("\nNo changes made to the dataset.")

if __name__ == "__main__":
    main()