from collections import Counter, deque
import time
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Configuration
MODEL_FILE = "sign_model.pth"
CONFIDENCE_THRESHOLD = 0.80
SMOOTHING_WINDOW = 10

# If you kept A-E in collect_data.py, this maps them to your actual sign names.
# If you already used custom names in dataset.csv, it will display those automatically.
DISPLAY_NAMES = {}

# 1. Define the same MLP architecture used in train_model.py
class HandSignMLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)

# 2. Load trained model onto CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(MODEL_FILE, map_location=device, weights_only=False)
classes = checkpoint["classes"]

model = HandSignMLP(checkpoint["input_size"], len(classes)).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print(f"Loaded {MODEL_FILE} on {device} | Classes: {classes}")

# 3. Initialize MediaPipe Hand Landmarker (Tasks API)
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
landmarker = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

def normalize_landmarks(hand_lms):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)
    relative = coords - coords[0]
    flat = relative.flatten()
    max_val = np.max(np.abs(flat))
    if max_val > 0:
        flat = flat / max_val
    return flat

# 4. Real-time webcam loop
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

pred_buffer = deque(maxlen=SMOOTHING_WINDOW)
last_ts = 0

print("Press 'q' to quit...")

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

        # Draw skeleton
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
        for x, y in pts:
            cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

        # Compute bounding box around the detected hand
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1, y1 = max(0, min(xs) - 20), max(0, min(ys) - 20)
        x2, y2 = min(w, max(xs) + 20), min(h, max(ys) + 20)

        # Run inference on GPU
        features = normalize_landmarks(hand_lms)
        tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            conf, idx = torch.max(probs, dim=0)
            conf = conf.item()
            raw_label = classes[idx.item()]

        if conf >= CONFIDENCE_THRESHOLD:
            pred_buffer.append(raw_label)
            stable_raw = Counter(pred_buffer).most_common(1)[0][0]
            display_text = f"{DISPLAY_NAMES.get(stable_raw, stable_raw)} ({conf * 100:.0f}%)"
            box_color = (0, 255, 0)
        else:
            display_text = "Uncertain"
            box_color = (0, 165, 255)

        # Draw bounding box and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(
            frame,
            display_text,
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            box_color,
            2,
        )
    else:
        pred_buffer.clear()

    cv2.imshow("Hand Sign Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

landmarker.close()
cap.release()
cv2.destroyAllWindows()