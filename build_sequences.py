import os
import numpy as np
from tqdm import tqdm

# --- Classes you want to classify ---
CLASSES = [
    'Back_of_hand',
    'Between Fingers',
    'Nails & Wrist',
    'Palm_to_Palm',
    'Thumbs',
    'background',
    'soap',
    'water'
]

DATA_DIR = "landmarks_npz"
SEQUENCE_LENGTH = 30   # frames per sequence
OUTPUT_DIR = "sequences"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------
# Normalization function
# -----------------------
def normalize_hand(rel):
    """
    Normalize landmarks to be relative to hand bounding box.
    Accepts:
        rel: (21,2) or flattened (42,) numpy array
    Returns:
        normalized (21,2)
    """
    rel = np.array(rel)
    if rel.ndim == 1:  # flattened
        rel = rel.reshape(21, 2)
    xs, ys = rel[:, 0], rel[:, 1]
    xs = (xs - xs.min()) / (xs.max() - xs.min() + 1e-6)
    ys = (ys - ys.min()) / (ys.max() - ys.min() + 1e-6)
    return np.stack([xs, ys], axis=-1)

# -----------------------
# Build sequences
# -----------------------
def build_sequences(class_name):
    class_dir = os.path.join(DATA_DIR, class_name)
    video_files = [os.path.join('landmarks_npz', f) 
                   for f in os.listdir('landmarks_npz') 
                   if f.startswith(cls) and f.endswith('.npz')]
    
    sequences = []
    labels = []

    for vf in tqdm(video_files, desc=f"Processing {class_name}"):
        loaded = np.load(vf, allow_pickle=True)

        # Some files may save with key 'landmarks', some as plain array
        if isinstance(loaded, np.lib.npyio.NpzFile):
            if "landmarks" in loaded.files:
                frames = loaded["landmarks"]
            else:
                frames = loaded[loaded.files[0]]  # take the first key
        else:
            frames = loaded  # .npy gives array directly

        # normalize all frames
        norm_frames = []
        for f in frames:
            # if two hands, take first hand only
            if f.ndim == 3 and f.shape[0] == 2:
                f = f[0]
            norm_frames.append(normalize_hand(f))
        
        # split into sequences
        for i in range(0, len(norm_frames) - SEQUENCE_LENGTH + 1, SEQUENCE_LENGTH):
            seq = norm_frames[i:i+SEQUENCE_LENGTH]
            sequences.append(np.array(seq))   # shape: (SEQUENCE_LENGTH, 21, 2)
            labels.append(CLASSES.index(class_name))

    return np.array(sequences), np.array(labels)

# -----------------------
# Main processing
# -----------------------
if __name__ == "__main__":
    all_sequences = []
    all_labels = []

    for cls in CLASSES:
        seqs, lbls = build_sequences(cls)
        if len(seqs) > 0:
            all_sequences.append(seqs)
            all_labels.append(lbls)

    X = np.concatenate(all_sequences, axis=0)
    y = np.concatenate(all_labels, axis=0)

    print(f"Final dataset shape: X={X.shape}, y={y.shape}")
    np.save(os.path.join(OUTPUT_DIR, "X.npy"), X)
    np.save(os.path.join(OUTPUT_DIR, "y.npy"), y)
    print(f"Sequences saved in {OUTPUT_DIR}")
    # Save classes too
    np.save(os.path.join(OUTPUT_DIR, "classes.npy"), np.array(CLASSES))
    print("Saved classes:", CLASSES)
