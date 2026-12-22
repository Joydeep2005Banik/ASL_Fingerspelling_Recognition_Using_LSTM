# Training ASL LSTM Model on Kaggle

## Setup

1. Go to [kaggle.com](https://kaggle.com) → **+ Create** → **New Notebook**
2. **Accelerator**: Set to **GPU T4 x2** (right sidebar → Settings)
3. **Add Dataset**: Right sidebar → **+ Add Input** → search for your ASL dataset (e.g. `ayuraj/asl-dataset`) → Add

> [!NOTE]
> The notebook auto-detects your dataset from `/kaggle/input/`. It works with any dataset that has subfolders named by class (e.g. `a/`, `b/`, `0/`, `1/`, etc.).

Then paste the following cells in order:

---

## Cell 1 — Install Dependencies & Download MediaPipe Model

```python
!pip install mediapipe torch torchvision scikit-learn matplotlib -q

import os
import torch

os.makedirs("/kaggle/working/data", exist_ok=True)
os.makedirs("/kaggle/working/models", exist_ok=True)

# ──────────────────────────── GPU Check ────────────────────────────────
if torch.cuda.is_available():
    num_gpus = torch.cuda.device_count()
    print(f"✓ {num_gpus} GPU(s) available:")
    for i in range(num_gpus):
        mem_gb = torch.cuda.get_device_properties(i).total_mem / 1024**3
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
    available_datasets = sorted([
        d for d in os.listdir(INPUT_ROOT)
        if os.path.isdir(os.path.join(INPUT_ROOT, d))
    ])
    print(f"\nDatasets found in /kaggle/input/: {available_datasets}")

    # Try each dataset — pick the first one that has class subdirectories
    for ds_name in available_datasets:
        ds_path = os.path.join(INPUT_ROOT, ds_name)
        subdirs = [d for d in os.listdir(ds_path) if os.path.isdir(os.path.join(ds_path, d))]
        if len(subdirs) >= 2:  # at least 2 class folders
            DATASET_DIR = ds_path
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
```

---

## Cell 2 — Extract Landmarks from Dataset Images

```python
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
# DATASET_DIR is inherited from Cell 1 (auto-detected)
OUTPUT_DIR = "/kaggle/working/data"
MODEL_PATH = "/kaggle/working/models/hand_landmarker.task"
IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}

print(f"Using dataset: {DATASET_DIR}")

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
```

---

## Cell 3 — Train the LSTM Model

This cell prints **every epoch** with train loss, train accuracy, val loss, and val accuracy.

```python
import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ──────────────────────────── Configuration ────────────────────────────
DATA_DIR = "/kaggle/working/data"
MODEL_DIR = "/kaggle/working/models"
os.makedirs(MODEL_DIR, exist_ok=True)

SEQ_LEN = 10
JITTER_STD = 0.02
EPOCHS = 50
LEARNING_RATE = 0.001
PATIENCE = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0

# Scale batch size by number of GPUs (each GPU gets BATCH_SIZE samples)
BATCH_SIZE = 64 * max(NUM_GPUS, 1)
print(f"Using {NUM_GPUS} GPU(s), batch size: {BATCH_SIZE}")


# ──────────────────────────── Dataset ──────────────────────────────────
class ASLSequenceDataset(Dataset):
    def __init__(self, landmarks, labels, seq_len=SEQ_LEN,
                 jitter_std=JITTER_STD, augment=True):
        self.landmarks = landmarks
        self.labels = labels
        self.seq_len = seq_len
        self.jitter_std = jitter_std
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        base = self.landmarks[idx].copy()
        label = self.labels[idx]
        if self.augment:
            scale = np.random.uniform(0.85, 1.15)
            base = base * scale
            angle = np.random.uniform(-15, 15) * np.pi / 180
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            base_reshaped = base.reshape(21, 3)
            x_rot = base_reshaped[:, 0] * cos_a - base_reshaped[:, 1] * sin_a
            y_rot = base_reshaped[:, 0] * sin_a + base_reshaped[:, 1] * cos_a
            base_reshaped[:, 0] = x_rot
            base_reshaped[:, 1] = y_rot
            base = base_reshaped.flatten()
            jitter = np.random.randn(self.seq_len, 63).astype(np.float32) * self.jitter_std
            sequence = np.tile(base, (self.seq_len, 1)) + jitter
        else:
            sequence = np.tile(base, (self.seq_len, 1))
        return (
            torch.tensor(sequence, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )


# ──────────────────────────── Model ────────────────────────────────────
class ASLLSTM(nn.Module):
    def __init__(self, input_size=63, hidden1=128, hidden2=64,
                 num_classes=36, dropout=0.3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=input_size, hidden_size=hidden1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(input_size=hidden1, hidden_size=hidden2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden2, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, _ = self.lstm2(out)
        out = self.dropout2(out)
        out = out[:, -1, :]
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out


# ──────────────────────────── Training Functions ───────────────────────
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for sequences, labels in loader:
        sequences, labels = sequences.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(sequences)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for sequences, labels in loader:
            sequences, labels = sequences.to(DEVICE), labels.to(DEVICE)
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return total_loss / total, correct / total, all_preds, all_labels


# ──────────────────────────── Main Training ────────────────────────────
print("Loading preprocessed landmarks...")
landmarks = np.load(os.path.join(DATA_DIR, "landmarks.npy"))
labels = np.load(os.path.join(DATA_DIR, "labels.npy"))

with open(os.path.join(DATA_DIR, "label_map.json")) as f:
    label_map = json.load(f)

num_classes = len(label_map)
idx_to_label = {v: k for k, v in label_map.items()}

print(f"Loaded {len(landmarks)} samples, {num_classes} classes")
print(f"Landmarks shape: {landmarks.shape}")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    landmarks, labels, test_size=0.2, random_state=42, stratify=labels
)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# Dataloaders
train_dataset = ASLSequenceDataset(X_train, y_train, augment=True)
test_dataset = ASLSequenceDataset(X_test, y_test, augment=False)

class_counts = np.bincount(y_train, minlength=num_classes).astype(float)
class_counts[class_counts == 0] = 1.0
sample_weights = 1.0 / class_counts[y_train]
sampler = WeightedRandomSampler(
    weights=torch.tensor(sample_weights, dtype=torch.double),
    num_samples=len(y_train),
    replacement=True,
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Model
model = ASLLSTM(input_size=63, hidden1=128, hidden2=64,
                num_classes=num_classes, dropout=0.3).to(DEVICE)

print(f"\nModel architecture:\n{model}")
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# Wrap in DataParallel to use all available GPUs
if NUM_GPUS > 1:
    model = nn.DataParallel(model)
    print(f"✓ Using DataParallel across {NUM_GPUS} GPUs: {[torch.cuda.get_device_name(i) for i in range(NUM_GPUS)]}")
else:
    print(f"Device: {DEVICE}")
print()

# Loss, optimizer, scheduler
class_counts_all = np.bincount(labels, minlength=num_classes).astype(float)
class_counts_all[class_counts_all == 0] = 1.0
weights = (1.0 / class_counts_all)
weights = weights / weights.sum() * num_classes
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(weights, dtype=torch.float32).to(DEVICE)
)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=5
)

# Training loop
train_losses, val_losses = [], []
train_accs, val_accs = [], []
best_val_loss = float("inf")
patience_counter = 0
best_model_path = os.path.join(MODEL_DIR, "asl_lstm_model.pth")

print("Starting training...")
print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>10} | {'Val Acc':>9} | {'LR':>10}")
print("-" * 72)

for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc, _, _ = evaluate(model, test_loader, criterion)

    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]['lr']

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    print(f"{epoch:>6} | {train_loss:>10.4f} | {train_acc:>8.1%} | {val_loss:>10.4f} | {val_acc:>8.1%} | {current_lr:>10.6f}")

    # Early stopping & checkpointing
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        # Unwrap DataParallel so the checkpoint works on single-GPU/CPU too
        state_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        torch.save({
            "model_state_dict": state_dict,
            "label_map": label_map,
            "idx_to_label": idx_to_label,
            "num_classes": num_classes,
            "seq_len": SEQ_LEN,
            "input_size": 63,
        }, best_model_path)
        print(f"       ✓ Model saved (val_loss improved to {val_loss:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"\n⏹ Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
            break

print(f"\nTraining complete! Best val loss: {best_val_loss:.4f}")
```

---

## Cell 4 — Plot Training History & Final Evaluation

```python
# ──────────────────────────── Plot Training History ────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(train_losses, label="Train Loss", linewidth=2)
ax1.plot(val_losses, label="Val Loss", linewidth=2)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("Training & Validation Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(train_accs, label="Train Acc", linewidth=2)
ax2.plot(val_accs, label="Val Acc", linewidth=2)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.set_title("Training & Validation Accuracy")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "training_history.png"), dpi=150)
plt.show()

# ──────────────────────────── Final Evaluation ─────────────────────────
print("\n" + "=" * 60)
print("Loading best model for final evaluation...")
checkpoint = torch.load(best_model_path, weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])

_, final_acc, preds, true_labels = evaluate(model, test_loader, criterion)
print(f"Best Validation Accuracy: {final_acc:.1%}")

all_label_indices = list(range(num_classes))
class_names = [idx_to_label[i] for i in all_label_indices]
print("\nClassification Report:")
print(classification_report(
    true_labels, preds,
    labels=all_label_indices,
    target_names=class_names,
    zero_division=0,
))

print(f"\nModel saved at: {best_model_path}")
```

---

## Cell 5 — Download the Model

After training, download `asl_lstm_model.pth` from the **Output** tab (right sidebar) and place it in your local `models/` folder.

```python
# Verify the saved model file
model_size = os.path.getsize(best_model_path) / 1024
print(f"Model file: {best_model_path}")
print(f"Model size: {model_size:.1f} KB")
print("\n→ Download from the Output tab in the right sidebar")
print("→ Place it in your local 'models/' folder to use with live_demo.py")
```
