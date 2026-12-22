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
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001
PATIENCE = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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

# ── Filter out classes with too few samples ────────────────────────────
# Classes like "nothing" or "del" may have very few detected hand landmarks.
# stratify requires at least 2 samples per class; we use a safer minimum of 5.
MIN_SAMPLES = 5

class_counts_raw = np.bincount(labels, minlength=num_classes)
print(f"\nPer-class sample counts:")
for idx in range(num_classes):
    name = idx_to_label.get(idx, f"?{idx}")
    count = class_counts_raw[idx]
    flag = " ⚠ DROPPED" if count < MIN_SAMPLES else ""
    print(f"  {name:>10}: {count:>5}{flag}")

# Keep only classes with enough samples
valid_classes = set(np.where(class_counts_raw >= MIN_SAMPLES)[0])
mask = np.isin(labels, list(valid_classes))
landmarks = landmarks[mask]
labels = labels[mask]

# Remap labels to contiguous 0..N-1
old_to_new = {}
new_label_map = {}
for new_idx, old_idx in enumerate(sorted(valid_classes)):
    old_name = idx_to_label[old_idx]
    old_to_new[old_idx] = new_idx
    new_label_map[old_name] = new_idx

labels = np.array([old_to_new[l] for l in labels], dtype=np.int64)
label_map = new_label_map
idx_to_label = {v: k for k, v in label_map.items()}
num_classes = len(label_map)

dropped = len(class_counts_raw) - num_classes
print(f"\nKept {num_classes} classes ({dropped} dropped), {len(landmarks)} samples")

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
print(f"Device: {DEVICE}\n")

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
        torch.save({
            "model_state_dict": model.state_dict(),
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