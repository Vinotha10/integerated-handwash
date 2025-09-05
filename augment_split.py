import os
import shutil
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import numpy as np
from sklearn.model_selection import train_test_split

# Paths
input_base = "dataset"        # images from extract_frames.py
output_base = "dataset_split" # final dataset with train/test

# Classes
classes = ["soap", "water", "background"]

# Target size for CNN input
IMG_SIZE = (128, 128)

# How many images we want per class after augmentation
TARGET_COUNT = 1000

# Augmentation generator
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode="nearest"
)

def augment_and_balance(class_name):
    class_path = os.path.join(input_base, class_name)
    images = os.listdir(class_path)

    all_data = []

    # Load existing images
    for img_file in images:
        img_path = os.path.join(class_path, img_file)
        img = load_img(img_path, target_size=IMG_SIZE)
        img_array = img_to_array(img)
        all_data.append(img_array)

    all_data = np.array(all_data)
    print(f"[INFO] {class_name} → {len(all_data)} original images")

    # Augment until TARGET_COUNT
    aug_images = []
    i = 0
    while len(all_data) + len(aug_images) < TARGET_COUNT:
        img = np.expand_dims(all_data[i % len(all_data)], 0)
        for batch in datagen.flow(img, batch_size=1):
            aug_images.append(batch[0].astype("uint8"))
            break
        i += 1

    print(f"[INFO] {class_name} → generated {len(aug_images)} augmented images")

    # Combine originals + augmented
    final_data = np.concatenate([all_data, np.array(aug_images)], axis=0)
    print(f"[INFO] {class_name} → total {len(final_data)} images")

    return final_data

# Make train/test split folders
for split in ["train", "test"]:
    for c in classes:
        os.makedirs(os.path.join(output_base, split, c), exist_ok=True)

# Process each class
for c in classes:
    data = augment_and_balance(c)

    # Train-test split (80-20)
    train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)

    # Save train images
    for i, img in enumerate(train_data):
        path = os.path.join(output_base, "train", c, f"{c}_train_{i:04d}.jpg")
        shutil.copyfile(os.path.join(input_base, c, os.listdir(os.path.join(input_base, c))[i % len(os.listdir(os.path.join(input_base, c)))]), path)

    # Save test images
    for i, img in enumerate(test_data):
        path = os.path.join(output_base, "test", c, f"{c}_test_{i:04d}.jpg")
        shutil.copyfile(os.path.join(input_base, c, os.listdir(os.path.join(input_base, c))[i % len(os.listdir(os.path.join(input_base, c)))]), path)

print("[INFO] Dataset ready in 'dataset_split/' folder!")
