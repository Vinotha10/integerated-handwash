import cv2
import os

# Path to your videos (CHANGE only if needed)
video_base_path = r"C:\Users\pavia\Videos\handwash"   # use raw string
output_base_path = "dataset"                          # images save aagura folder

# Classes mapping (video folder → image folder)
classes = {
    "with soap": "soap",
    "without soap": "water",
    "background": "background"
}

# Ensure output dirs exist
for c in classes.values():
    os.makedirs(os.path.join(output_base_path, c), exist_ok=True)

# Extract frames function
def extract_frames(video_path, output_dir, class_name, frame_skip=5):
    cap = cv2.VideoCapture(video_path)
    count = 0
    saved = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        # Save every Nth frame
        if count % frame_skip == 0:
            filename = f"{class_name}_{saved:04d}.jpg"
            cv2.imwrite(os.path.join(output_dir, filename), frame)
            saved += 1
        count += 1
    cap.release()
    print(f"[INFO] {video_path} → {saved} frames saved to {output_dir}")

# Loop through all classes
for folder_name, class_name in classes.items():
    folder_path = os.path.join(video_base_path, folder_name)
    if not os.path.exists(folder_path):
        continue
    for file in os.listdir(folder_path):
        if file.endswith(".mp4"):
            video_path = os.path.join(folder_path, file)
            output_dir = os.path.join(output_base_path, class_name)
            extract_frames(video_path, output_dir, class_name)
