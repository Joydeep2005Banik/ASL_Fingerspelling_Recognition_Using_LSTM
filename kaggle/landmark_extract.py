import os
import json
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python.vision.hand_landmarker import (
    HandLandmarker,
    HandLandmarkerOptions,
)
from mediapipe.tasks.python import BaseOptions

# ──────────────────────────── Configuration ────────────────────────────
OUTPUT_DIR = "/kaggle/working/data"
MODEL_PATH = "/kaggle/working/models/hand_landmarker.task"
IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}

# Auto-detect dataset: walk /kaggle/input/ to find the directory with class folders
DATASET_DIR = None
INPUT_ROOT = "/kaggle/input"

for dirpath, dirnames, filenames in os.walk(INPUT_ROOT):
    if len(dirnames) >= 10:  # ASL has 26+ classes; 10 is a safe threshold
        DATASET_DIR = dirpath
        break

# Fallback: first directory with ≥ 2 subdirectories (not the root itself)
if DATASET_DIR is None:
    for dirpath, dirnames, filenames in os.walk(INPUT_ROOT):
        if len(dirnames) >= 2 and dirpath != INPUT_ROOT:
            DATASET_DIR = dirpath
            break

if DATASET_DIR is None:
    raise FileNotFoundError(
        "No dataset found in /kaggle/input/. "
        "Add an ASL dataset via the sidebar → + Add Input."
    )

print(f"✓ Auto-detected dataset: {DATASET_DIR}")

# Create HandLandmarker
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = HandLandmarker.create_from_options(options)


def extract_landmarks_from_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return None
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    result = landmarker.detect(mp_image)
    if not result.hand_landmarks:
        return None
    hand_landmarks = result.hand_landmarks[0]
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    wrist = coords[0].copy()
    coords -= wrist
    max_dist = np.sqrt((coords[:, :2] ** 2).sum(axis=1)).max()
    if max_dist > 1e-6:
        coords /= max_dist
    return coords.flatten()


# ──────────────────────────── Process Dataset ──────────────────────────
class_dirs = sorted([
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, d)) and d != "asl_dataset"
])

print(f"Found {len(class_dirs)} classes: {class_dirs}")

label_map = {name: idx for idx, name in enumerate(class_dirs)}
all_landmarks = []
all_labels = []
skipped = 0
processed = 0

for class_name in class_dirs:
    class_path = os.path.join(DATASET_DIR, class_name)
    image_files = sorted([
        f for f in os.listdir(class_path)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ])

    class_count = 0
    for img_file in image_files:
        img_path = os.path.join(class_path, img_file)
        landmarks = extract_landmarks_from_image(img_path)
        if landmarks is not None:
            all_landmarks.append(landmarks)
            all_labels.append(label_map[class_name])
            class_count += 1
            processed += 1
        else:
            skipped += 1

    print(f"  Class '{class_name}': {class_count}/{len(image_files)} images processed")

landmarks_array = np.array(all_landmarks, dtype=np.float32)
labels_array = np.array(all_labels, dtype=np.int64)

np.save(os.path.join(OUTPUT_DIR, "landmarks.npy"), landmarks_array)
np.save(os.path.join(OUTPUT_DIR, "labels.npy"), labels_array)
with open(os.path.join(OUTPUT_DIR, "label_map.json"), "w") as f:
    json.dump(label_map, f, indent=2)

landmarker.close()

print(f"\n{'='*50}")
print(f"Extraction complete!")
print(f"  Total processed: {processed}")
print(f"  Total skipped: {skipped}")
print(f"  Landmarks shape: {landmarks_array.shape}")
print(f"  Labels shape: {labels_array.shape}")