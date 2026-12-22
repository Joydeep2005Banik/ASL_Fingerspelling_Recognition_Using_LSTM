!pip install mediapipe torch torchvision scikit-learn matplotlib seaborn -q

import os
import torch

os.makedirs("/kaggle/working/data", exist_ok=True)
os.makedirs("/kaggle/working/models", exist_ok=True)

# ──────────────────────────── GPU Check ────────────────────────────────
if torch.cuda.is_available():
    num_gpus = torch.cuda.device_count()
    print(f"✓ {num_gpus} GPU(s) available:")
    for i in range(num_gpus):
        mem_gb = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({mem_gb:.1f} GB)")
    print(f"  CUDA version: {torch.version.cuda}")
    if num_gpus < 2:
        print("  ⚠ Only 1 GPU detected. For dual-GPU, select 'GPU T4 x2' in Settings.")
else:
    print("✗ WARNING: No GPU detected! Training will be slow.")
    print("  Go to Settings → Accelerator → select GPU T4 x2 or P100")

# ──────────────────────────── Dataset Path Check ───────────────────────
# Auto-detect the dataset from /kaggle/input/
# If you have multiple datasets, set DATASET_DIR manually:
#   DATASET_DIR = "/kaggle/input/your-dataset-name"

DATASET_DIR = None
INPUT_ROOT = "/kaggle/input"

if os.path.exists(INPUT_ROOT):
    print(f"\nScanning {INPUT_ROOT} for dataset with class folders...")

    # Walk the entire input tree to find a directory with ≥ 10 subdirectories
    # (class folders like A/, B/, C/, ...) — handles arbitrarily nested datasets
    for dirpath, dirnames, filenames in os.walk(INPUT_ROOT):
        if len(dirnames) >= 10:  # ASL has 26+ classes; 10 is a safe threshold
            DATASET_DIR = dirpath
            print(f"  Found class-level directory: {dirpath}")
            break

    # Fallback: try ≥ 2 subdirectories if no directory has ≥ 10
    if DATASET_DIR is None:
        for dirpath, dirnames, filenames in os.walk(INPUT_ROOT):
            if len(dirnames) >= 2 and dirpath != INPUT_ROOT:
                DATASET_DIR = dirpath
                print(f"  Found candidate directory: {dirpath}")
                break

if DATASET_DIR is None:
    print("\n✗ ERROR: No dataset found in /kaggle/input/")
    print("  Go to the right sidebar → + Add Input → search for an ASL dataset → Add")
    raise FileNotFoundError("No dataset found in /kaggle/input/")

# Validate the detected dataset
class_dirs = sorted([
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, d)) and d != "asl_dataset"
])
total_images = 0
for d in class_dirs:
    total_images += len(os.listdir(os.path.join(DATASET_DIR, d)))

print(f"\n✓ Using dataset: {DATASET_DIR}")
print(f"  Classes: {len(class_dirs)}")
print(f"  Total files: {total_images}")
print(f"  Classes list: {class_dirs}")

# Download MediaPipe hand landmarker model
!wget -q -O /kaggle/working/models/hand_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

print("\n✓ Setup complete!")