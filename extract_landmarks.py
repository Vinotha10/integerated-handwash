# extract_landmarks.py
import os, glob, numpy as np, cv2
import mediapipe as mp
from tqdm import tqdm

mp_hands = mp.solutions.hands

def landmark_px_list(landmarks, w, h):
    return [(lm.x * w, lm.y * h) for lm in landmarks.landmark]

import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames_landmarks = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image)

        if results.multi_hand_landmarks:
            # take first hand
            hand_landmarks = results.multi_hand_landmarks[0]
            coords = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark])
        else:
            # fallback: zero array if no hand detected
            coords = np.zeros((21, 2))

        frames_landmarks.append(coords)

    cap.release()
    # stack ensures uniform shape
    return np.stack(frames_landmarks)  # shape (F, 21, 2)

if __name__ == "__main__":
    src = "dataset"
    out = "landmarks_npz"
    os.makedirs(out, exist_ok=True)
    for cls in os.listdir(src):
        cls_dir = os.path.join(src, cls)
        if not os.path.isdir(cls_dir): continue
        for v in glob.glob(os.path.join(cls_dir, "*.*")):
            print("Processing", v)
            arr = process_video(v)
            if arr is None: continue
            base = os.path.splitext(os.path.basename(v))[0]
            np.savez_compressed(os.path.join(out, f"{cls}__{base}.npz"), landmarks=arr, label=cls)
