"""
Audio-Only MLP Classifier for Tap Classification
------------------------------------------------
- Loads NPZ files with audio segments and labels
- Optionally selects specific label IDs (e.g. [1,2,3])
- Extracts raw or MFCC features
- Trains a simple MLP and plots confusion matrix & loss curve
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import librosa
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from pathlib import Path
import random

# CONFIG 
TRAIN_PATH = "data_path_here"
TEST_PATH  = "data_path_here"
# SELECT_LABELS = [1, 2, 3]
SELECT_LABELS = [0, 1, 2]
USE_MFCC = False
N_MFCC = 20
EPOCHS = 100
BATCH_SIZE = 4
LR = 1e-3
PATIENCE = 20 # early stopping patience
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Reproducibility     
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


def load_dataset(path):
    data = np.load(path, allow_pickle=True)
    return data["audio_segments"], data["labels"], data["fs"]


def filter_and_remap_labels(audio_segments, labels, fs, select_labels):
    """Filter dataset and remap selected labels to contiguous [0..N-1]."""
    mask = np.isin(labels, select_labels)
    filtered_audio = audio_segments[mask]
    filtered_labels = labels[mask]
    filtered_fs = fs[mask]

    unique_selected = sorted(np.unique(filtered_labels))
    label_map = {lab: i for i, lab in enumerate(unique_selected)}
    mapped_labels = np.array([label_map[int(lab)] for lab in filtered_labels], dtype=int)

    print(f"Selected labels: {unique_selected} → mapped to {list(label_map.values())}")
    print(f"Total samples kept: {len(mapped_labels)} / {len(labels)}")

    return filtered_audio, mapped_labels, filtered_fs


def extract_features(audio_segments, fs_arr):
    """Extract MFCC or normalized raw waveform features."""
    feats = []
    for i, seg in enumerate(audio_segments):
        sr = int(fs_arr[i])
        x = np.array(seg, dtype=np.float32)
        x = x / (np.abs(x).max() + 1e-8)  # normalize amplitude

        if USE_MFCC:
            mfcc = librosa.feature.mfcc(y=x, sr=sr, n_mfcc=N_MFCC)
            feat = np.mean(mfcc, axis=1)
        else:
            max_len = sr  # 1 sec window
            if len(x) > max_len:
                x = x[:max_len]
            else:
                x = np.pad(x, (0, max_len - len(x)))
            feat = x
        feats.append(feat)
    return np.stack(feats, axis=0)


class AudioMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )


    def forward(self, x):
        return self.net(x)


def prepare_data(path, select_labels):
    X, y, fs = load_dataset(path)
    X, y, fs = filter_and_remap_labels(X, y, fs, select_labels)
    Xf = extract_features(X, fs)
    return torch.tensor(Xf, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def train_one_epoch(model, X, y, optimizer, criterion):
    model.train()
    perm = torch.randperm(len(X))
    total_loss = 0
    for i in range(0, len(X), BATCH_SIZE):
        idx = perm[i:i+BATCH_SIZE]
        xb, yb = X[idx].to(DEVICE), y[idx].to(DEVICE)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / (len(X) // BATCH_SIZE + 1)


def evaluate(model, X, y, criterion=None):
    model.eval()
    with torch.no_grad():
        logits = model(X.to(DEVICE))
        preds = logits.argmax(1).cpu().numpy()
        acc = (preds == y.numpy()).mean() * 100
        val_loss = criterion(logits, y.to(DEVICE)).item() if criterion else None
    return preds, acc, val_loss


def plot_confusion(y_true, y_pred, num_classes):
    cm = confusion_matrix(y_true, y_pred, normalize="true") * 100
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=list(range(num_classes)))
    disp.plot(cmap="Blues", values_format=".1f")
    plt.title("Confusion Matrix (%)")
    plt.tight_layout()
    plt.show()


def plot_loss_curve(losses, val_losses):
    plt.figure(figsize=(6,4))
    plt.plot(losses, label="Train Loss", marker='o')
    plt.plot(val_losses, label="Val Loss", marker='x')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    print(f"Using device: {DEVICE}")

    #  Load data 
    X_train, y_train = prepare_data(TRAIN_PATH, SELECT_LABELS)
    X_test, y_test = prepare_data(TEST_PATH, SELECT_LABELS)

    input_dim = X_train.shape[1]
    num_classes = len(torch.unique(y_train))
    print(f"Samples: train={len(X_train)}, test={len(X_test)}, input_dim={input_dim}, classes={num_classes}")

    #  Model & Optimizer 
    model = AudioMLP(input_dim, num_classes).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=PATIENCE)
    criterion = nn.CrossEntropyLoss()

    #  Training Loop 
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    train_losses, val_losses = [], []

    from tqdm import trange
    
    print("\nTraining...")
    pbar = trange(EPOCHS, desc="Epochs", position=0)
    for epoch in pbar:
        train_loss = train_one_epoch(model, X_train, y_train, optimizer, criterion)
        _, _, val_loss = evaluate(model, X_test, y_test, criterion)
        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        pbar.set_postfix({
            'Train Loss': f'{train_loss:.4f}',
            'Val Loss': f'{val_loss:.4f}',
            'LR': f'{optimizer.param_groups[0]["lr"]:.1e}'
        })

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            best_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\nEarly stopping at epoch {epoch+1} (best epoch {best_epoch+1})")
                break

    #  Restore best model 
    model.load_state_dict(best_state)

    #  Evaluate 
    preds, acc, _ = evaluate(model, X_test, y_test)
    print(f"\nFinal Test Accuracy: {acc:.2f}%")

    #  Plots 
    plot_loss_curve(train_losses, val_losses)
    plot_confusion(y_test.numpy(), preds, num_classes)


if __name__ == "__main__":
    main()
