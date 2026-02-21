"""
Audio-Only SVM Classifier for Tap Classification
------------------------------------------------
- Loads NPZ files with audio segments and labels
- Optionally selects specific label IDs (e.g. [1,2,3])
- Extracts raw or MFCC features
- Trains an SVM classifier and plots confusion matrix
"""

import numpy as np
import librosa
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import matplotlib.pyplot as plt
from pathlib import Path
import random

#CONFIG
TRAIN_PATH = "data_path_here"
TEST_PATH  = "data_path_here"
# SELECT_LABELS = [1, 2,3]
SELECT_LABELS = [1, 2, 3]

Label_map = {
    "pla10": 1,
    "pla15": 2,
    "pla20": 3,
}


USE_MFCC = True
N_MFCC = 20
KERNEL = "rbf"      # can be "linear", "poly", "rbf", "sigmoid"
C = 1.0             # regularization parameter
GAMMA = "scale"     # kernel coefficient

SEED = 42
# Reproducibility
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
        # print("Feature dim:", feat.shape)

        feats.append(feat)
    return np.stack(feats, axis=0)


def prepare_data(path, select_labels):
    X, y, fs = load_dataset(path)
    X, y, fs = filter_and_remap_labels(X, y, fs, select_labels)
    Xf = extract_features(X, fs)
    return Xf, y


def plot_confusion(y_true, y_pred, num_classes):
    cm = confusion_matrix(y_true, y_pred, normalize="true") * 100
    # Build display labels aligned with remapped indices [0..N-1]. If we have a
    # Label_map of name->original_id and SELECT_LABELS, map sorted selected ids
    # to names, matching the remap logic in filter_and_remap_labels.
    try:
        inv_label_map = {v: k for k, v in Label_map.items()}
        selected_sorted = sorted([lab for lab in SELECT_LABELS if lab in inv_label_map])
        if len(selected_sorted) == num_classes:
            display_labels = [inv_label_map[lab] for lab in selected_sorted]
        else:
            display_labels = list(range(num_classes))
    except Exception:
        display_labels = list(range(num_classes))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=display_labels)
    disp.plot(cmap="Blues", values_format=".1f")
    plt.title("Confusion Matrix (%)")
    plt.tight_layout()
    plt.show()


def main():
    print("Using CPU (SVM does not support CUDA)")

    #Load data
    X_train, y_train = prepare_data(TRAIN_PATH, SELECT_LABELS)
    X_test, y_test = prepare_data(TEST_PATH, SELECT_LABELS)
    num_classes = len(np.unique(y_train))
    print(f"Samples: train={len(X_train)}, test={len(X_test)}, features={X_train.shape[1]}, classes={num_classes}")

    #Train SVM
    print("\nTraining SVM...")
    clf = make_pipeline(StandardScaler(), SVC(kernel=KERNEL, C=C, gamma=GAMMA, random_state=SEED))
    clf.fit(X_train, y_train)

    #Evaluate 
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100
    print(f"\n Final Test Accuracy: {acc:.2f}%")

    print("Support Vectors per class:", clf.named_steps['svc'].n_support_)
    print("Unique predicted labels:", np.unique(y_pred))


    #Confusion Matrix
    plot_confusion(y_test, y_pred, num_classes)


if __name__ == "__main__":
    main()
