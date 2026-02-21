"""
Audio-Only KNN Classifier for Tap Classification + PCA Visualization

- Loads NPZ files with audio segments and labels
- Optionally selects specific label IDs (e.g. [1,2,3])
- Extracts raw or MFCC features
- Trains a KNN classifier and plots confusion matrix
- Visualizes PCA-projected features with class labels
"""

import numpy as np
import librosa
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from pathlib import Path
import random

#CONFIG
TRAIN_PATH = "data_path_here"
TEST_PATH  = "data_path_here"
SELECT_LABELS = [0, 1, 2]

Label_map = {
    "beef": 0,
    "chicken": 1,
    "pork": 2,
}

USE_MFCC = True
N_MFCC = 20

# KNN Hyperparameters 
N_NEIGHBORS = 5
WEIGHTS = "distance" # "uniform" or "distance"
METRIC = "minkowski"
P = 2

# PCA Visualization 
PCA_DIM = 2
SHOW_PREDICTED = True

SEED = 42


np.random.seed(SEED)
random.seed(SEED)


def load_dataset(path):
    data = np.load(path, allow_pickle=True)
    return data["audio_segments"], data["labels"], data["fs"]


def filter_and_remap_labels(audio_segments, labels, fs, select_labels):
    mask = np.isin(labels, select_labels)
    filtered_audio = audio_segments[mask]
    filtered_labels = labels[mask]
    filtered_fs = fs[mask]

    unique_selected = sorted(np.unique(filtered_labels))
    label_map = {lab: i for i, lab in enumerate(unique_selected)}
    mapped_labels = np.array([label_map[int(lab)] for lab in filtered_labels], dtype=int)

    print(f"Selected labels: {unique_selected} → mapped to {list(label_map.values())}")
    print(f"Total samples kept: {len(mapped_labels)} / {len(labels)}")
    return filtered_audio, mapped_labels, filtered_fs, unique_selected


def extract_features(audio_segments, fs_arr):
    feats = []
    for i, seg in enumerate(audio_segments):
        sr = int(fs_arr[i])
        x = np.array(seg, dtype=np.float32)
        x = x / (np.abs(x).max() + 1e-8)

        if USE_MFCC:
            mfcc = librosa.feature.mfcc(y=x, sr=sr, n_mfcc=N_MFCC)
            feat = np.mean(mfcc, axis=1)
        else:
            max_len = sr
            if len(x) > max_len:
                x = x[:max_len]
            else:
                x = np.pad(x, (0, max_len - len(x)))
            feat = x

        feats.append(feat)
    return np.stack(feats, axis=0)


def prepare_data(path, select_labels):
    X, y, fs = load_dataset(path)
    X, y, fs, unique_labels = filter_and_remap_labels(X, y, fs, select_labels)
    Xf = extract_features(X, fs)
    return Xf, y, unique_labels


def plot_confusion(y_true, y_pred, num_classes, label_names):
    cm = confusion_matrix(y_true, y_pred, normalize="true") * 100
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=label_names)
    disp.plot(cmap="Blues", values_format=".1f")
    plt.title("Confusion Matrix (%)")
    plt.tight_layout()
    plt.show()


def visualize_pca(X, y_true, y_pred=None, label_names=None, title="PCA Feature Visualization"):
    """Visualize PCA-transformed features in 2D or 3D with class labels."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=PCA_DIM, random_state=SEED)
    X_pca = pca.fit_transform(X_scaled)

    colors = plt.cm.tab10(np.linspace(0, 1, len(np.unique(y_true))))

    if PCA_DIM == 2:
        plt.figure(figsize=(7, 6))
        for i, c in enumerate(np.unique(y_true)):
            idx = y_true == c
            label = label_names[i] if label_names is not None and i < len(label_names) else f"Class {c}"
            plt.scatter(X_pca[idx, 0], X_pca[idx, 1],
                        label=label, color=colors[i], alpha=0.75, edgecolor="k")

        if SHOW_PREDICTED and y_pred is not None:
            mismatched = y_true != y_pred
            plt.scatter(X_pca[mismatched, 0], X_pca[mismatched, 1],
                        marker="x", color="red", s=60, label="Misclassified")

        plt.title(title)
        plt.xlabel("PCA 1")
        plt.ylabel("PCA 2")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()

    elif PCA_DIM == 3:
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        for i, c in enumerate(np.unique(y_true)):
            idx = y_true == c
            label = label_names[i] if label_names is not None and i < len(label_names) else f"Class {c}"
            ax.scatter(X_pca[idx, 0], X_pca[idx, 1], X_pca[idx, 2],
                       label=label, color=colors[i], alpha=0.75, edgecolor="k")

        if SHOW_PREDICTED and y_pred is not None:
            mismatched = y_true != y_pred
            ax.scatter(X_pca[mismatched, 0], X_pca[mismatched, 1], X_pca[mismatched, 2],
                       marker="x", color="red", s=60, label="Misclassified")

        ax.set_title(title)
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        ax.set_zlabel("PCA 3")
        ax.legend()
        plt.tight_layout()
        plt.show()


def main():
    print("Using CPU (KNN does not support CUDA)")

    # Load data 
    X_train, y_train, label_ids = prepare_data(TRAIN_PATH, SELECT_LABELS)
    X_test, y_test, _ = prepare_data(TEST_PATH, SELECT_LABELS)
    num_classes = len(np.unique(y_train))

    # Map numeric IDs back to human-readable names
    inv_label_map = {v: k for k, v in Label_map.items()}
    label_names = [inv_label_map[l] if l in inv_label_map else str(l) for l in label_ids]

    print(f"Samples: train={len(X_train)}, test={len(X_test)}, features={X_train.shape[1]}, classes={num_classes}")
    print("Label Names:", label_names)

    # Train KNN 
    print("\nTraining KNN...")
    clf = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(
            n_neighbors=N_NEIGHBORS,
            weights=WEIGHTS,
            metric=METRIC,
            p=P,
            n_jobs=-1
        )
    )
    clf.fit(X_train, y_train)

    #Evaluate 
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100
    print(f"\nFinal Test Accuracy: {acc:.2f}%")
    print("Unique predicted labels:", np.unique(y_pred))

    #Confusion Matrix 
    plot_confusion(y_test, y_pred, num_classes, label_names)

    # PCA Visualization 
    visualize_pca(X_test, y_test, y_pred, label_names=label_names,
                  title="PCA Projection of Test Features (True Labels)")


if __name__ == "__main__":
    main()
