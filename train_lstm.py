# train_lstm.py
import numpy as np, os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Bidirectional, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

DATA_DIR = "sequences"

# --- Load data ---
X = np.load(os.path.join(DATA_DIR,"X.npy"))
y = np.load(os.path.join(DATA_DIR,"y.npy"))
classes = np.load(os.path.join(DATA_DIR,"classes.npy"))
num_classes = len(classes)
print("Classes:", classes)

# --- Flatten last two dimensions if 4D ---
if X.ndim == 4:  # (samples, timesteps, landmarks, coords)
    num_samples, WINDOW, num_landmarks, coords = X.shape
    FEATURE_DIM = num_landmarks * coords
    X = X.reshape(num_samples, WINDOW, FEATURE_DIM)
else:
    WINDOW, FEATURE_DIM = X.shape[1], X.shape[2]

# --- Normalize features ---
X = X / np.max(X)

# --- Data augmentation (Gaussian noise) ---
X_aug = X + np.random.normal(0, 0.01, X.shape)
y_aug = y.copy()
X = np.concatenate([X, X_aug], axis=0)
y = np.concatenate([y, y_aug], axis=0)

# --- Shuffle + split ---
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.12, random_state=42, stratify=y
)
y_train_cat = to_categorical(y_train, num_classes)
y_val_cat = to_categorical(y_val, num_classes)

print("Window:", WINDOW, "Feature dim:", FEATURE_DIM)

# --- Compute class weights ---
y_integers = np.argmax(y_train_cat, axis=1)
class_weights = compute_class_weight("balanced", classes=np.unique(y_integers), y=y_integers)
class_weights = dict(enumerate(class_weights))
print("Class weights:", class_weights)

# --- Build LSTM model ---
model = Sequential([
    tf.keras.layers.Input(shape=(WINDOW, FEATURE_DIM)),
    Dense(32, activation='relu'),            # Optional feature reduction
    BatchNormalization(),                     # Stabilize training
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.5),
    Bidirectional(LSTM(32)),
    Dropout(0.45),
    Dense(64, activation="relu"),
    Dense(num_classes, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# --- Callbacks ---
os.makedirs("models", exist_ok=True)
ckpt = ModelCheckpoint("models/step_lstm.h5", monitor="val_accuracy", save_best_only=True, verbose=1)
es = EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=5, min_lr=1e-5, verbose=1)

# --- Train ---
history = model.fit(
    X_train, y_train_cat,
    validation_data=(X_val, y_val_cat),
    epochs=80,
    batch_size=32,
    callbacks=[ckpt, es, reduce_lr],
    class_weight=class_weights
)

# --- Save final model ---
model.save("models/step_lstm_final.h5")
print("Saved model and classes.")
