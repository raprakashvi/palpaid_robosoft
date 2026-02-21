"""
Audio-Only SVM Classifier with 5-Fold CV + Final Test Evaluation
----------------------------------------------------------------
- Loads NPZ files with audio segments and labels
- Optionally selects specific label IDs (e.g. [0,1,2])
- Extracts raw or MFCC features
- Performs 5-fold cross-validation on training data
- Retrains on full train set and evaluates on held-out test set
"""

import numpy as np
import librosa
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
import matplotlib.pyplot as plt
import random

# CONFIG
TRAIN_PATH = "data_path_here"
TEST_PATH  = "data_path_here"
csv_path = "data_path_here"
SELECT_LABELS = [0, 1, 2]
Label_map = {
    "beef": 0,
    "chicken": 1,
    "pork": 2,
}

color_map = {
    "beef": "#a53860",
    "chicken": "#e56b6f",
    "pork": "#6d597a"
}

# Label_map = {
#     "pla10": 0,
#     "pla15": 1,
#     "pla20": 2,
# }

# color_map = {
#     "pla10": "#a53860",
#     "pla15": "#e56b6f",
#     "pla20": "#6d597a"
# }

USE_MFCC = True
N_MFCC = 20
KERNEL = "rbf" # "linear", "poly", "rbf", "sigmoid"
C = 1.0
GAMMA = "scale"
N_SPLITS = 5
SEED = 42

np.random.seed(SEED)
random.seed(SEED)


def load_dataset(path):
    data = np.load(path, allow_pickle=True)
    return data["audio_segments"], data["labels"], data["fs"]

def pretty_label(name: str) -> str:
    """Return cleaner version of label for plotting (PLA 10, PLA 15, etc.)."""
    if name.lower().startswith("pla"):
        return "PLA " + name[3:]  # e.g. pla10 → PLA 10
    else:
        return name.capitalize()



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
        x = x / (np.abs(x).max() + 1e-8)
        if USE_MFCC:
            mfcc = librosa.feature.mfcc(y=x, sr=sr, n_mfcc=N_MFCC)
            feat = np.mean(mfcc, axis=1)
        else:
            max_len = sr
            x = x[:max_len] if len(x) > max_len else np.pad(x, (0, max_len - len(x)))
            feat = x
        feats.append(feat)
    return np.stack(feats, axis=0)


def prepare_data(path, select_labels):
    X, y, fs = load_dataset(path)
    X, y, fs = filter_and_remap_labels(X, y, fs, select_labels)
    Xf = extract_features(X, fs)
    return Xf, y

def plot_confusion(y_true, y_pred, num_classes, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred, normalize="true") * 100
    try:
        inv_label_map = {v: k for k, v in Label_map.items()}
        selected_sorted = sorted([lab for lab in SELECT_LABELS if lab in inv_label_map])
        if len(selected_sorted) == num_classes:
            # display_labels = [inv_label_map[lab] for lab in selected_sorted]
            display_labels = [pretty_label(inv_label_map[lab]) for lab in selected_sorted]

        else:
            display_labels = list(range(num_classes))
    except Exception:
        display_labels = list(range(num_classes))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(cmap="Reds", values_format=".1f")

    # Custom colormap for boxes
    ax = plt.gca()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            label_name = display_labels[j] if isinstance(display_labels[j], str) else str(display_labels[j])
            color = color_map.get(label_name, "#eeeeee") if i == j else None
            if color and i == j:
                # Get the patch (box) for the diagonal
                rect = ax.findobj(match=lambda x: hasattr(x, "get_x") and hasattr(x, "get_y") and hasattr(x, "set_facecolor"))
                # Find the correct patch for (i, j) diagonal
                count = -1
                for patch in rect:
                    if hasattr(patch, "get_x") and hasattr(patch, "get_y"):
                        count += 1
                        if count == i * cm.shape[1] + j:
                            patch.set_facecolor(color)
                            break

    # Font and layout adjustments 
    # ax.set_title(f"{title} (%)", fontsize=18, fontweight="bold", pad=16)
    ax.set_xlabel("Predicted Label", fontsize=18, fontweight="bold", labelpad=12)
    ax.set_ylabel("True Label", fontsize=18, fontweight="bold", labelpad=12)

    ax.tick_params(axis="x", labelsize=16)
    ax.tick_params(axis="y", labelsize=16)

    # Increase text size inside cells
    for text in ax.texts:
        text.set_fontsize(14)
        text.set_fontweight("bold")

    plt.tight_layout()
    # save figure
    plt.savefig(f"./mic_esp32-2/data/experimental_data/pla/train_test/confusion_matrix_{title}.png", dpi=300, bbox_inches="tight")
    plt.show()



def main():
    print("Using CPU (SVM does not support CUDA)\n")

    #Load data
    X_train, y_train = prepare_data(TRAIN_PATH, SELECT_LABELS)
    X_test, y_test = prepare_data(TEST_PATH, SELECT_LABELS)
    num_classes = len(np.unique(y_train))
    print(f"\nSamples: train={len(X_train)}, test={len(X_test)}, features={X_train.shape[1]}, classes={num_classes}")

    base_clf = make_pipeline(StandardScaler(),
                             SVC(kernel=KERNEL, C=C, gamma=GAMMA, random_state=SEED))

    # 1. Cross Validation 
    print(f"\nPerforming {N_SPLITS}-Fold Stratified Cross Validation...\n")
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_accs = []
    fold_class_accs = {c: [] for c in range(num_classes)}
    all_y_true, all_y_pred = [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
        y_val_fold = y_train[val_idx]

        if len(np.unique(y_val_fold)) < num_classes:
            print(f"Skipping Fold {fold}: missing some classes ({np.unique(y_val_fold)})")
            continue

        clf = clone(base_clf)
        clf.fit(X_train[train_idx], y_train[train_idx])
        y_pred = clf.predict(X_train[val_idx])
        y_true = y_train[val_idx]

        acc = accuracy_score(y_true, y_pred) * 100
        fold_accs.append(acc)
        print(f"Fold {fold}: Overall Accuracy = {acc:.2f}%")

        for c in range(num_classes):
            class_mask = (y_true == c)
            if np.any(class_mask):
                class_acc = accuracy_score(y_true[class_mask], y_pred[class_mask]) * 100
                fold_class_accs[c].append(class_acc)

        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)

    if len(fold_accs) == 0:
        print("No valid folds contained all classes. Try fewer splits or more data.")
        return

    mean_acc = np.mean(fold_accs)
    std_acc = np.std(fold_accs)
    print(f"\nMean 5-Fold CV Accuracy: {mean_acc:.2f}% ± {std_acc:.2f}%")

    print("\nPer-Class Cross-Validation Accuracy (mean ± std):")
    for c in range(num_classes):
        if len(fold_class_accs[c]) > 0:
            mean_c = np.mean(fold_class_accs[c])
            std_c = np.std(fold_class_accs[c])
            print(f"  Class {c}: {mean_c:.2f}% ± {std_c:.2f}%")
        else:
            print(f"  Class {c}: (no validation samples)")

    # save csv file for fold_class_accs for each class accuracy with class name and accuracy value
    with open(csv_path, "w") as f:
        f.write("Class,Accuracy\n")
        for c in range(num_classes):
            if len(fold_class_accs[c]) > 0:
                mean_c = np.mean(fold_class_accs[c])
                std_c = np.std(fold_class_accs[c])
                f.write(f"{c},{mean_c:.2f},{std_c:.2f}\n")
            else:
                f.write(f"{c},(no validation samples)\n")

   

    #Boxplot
    plt.figure(figsize=(7, 7))
    data_to_plot = [fold_class_accs[c] if len(fold_class_accs[c]) > 0 else [0] for c in range(num_classes)]
    inv_label_map = {v: k for k, v in Label_map.items()}
    selected_sorted = sorted([lab for lab in SELECT_LABELS if lab in inv_label_map])
    labels = [inv_label_map[lab] for lab in selected_sorted]
    plt.boxplot(data_to_plot, tick_labels=labels, patch_artist=True,
                boxprops=dict(facecolor='lightblue', alpha=0.7),
                medianprops=dict(color='red', linewidth=2))
    plt.ylabel("Cross-Validation Accuracy (%)")
    plt.title("Per-Class Accuracy Across 5 Folds")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    if len(all_y_true) > 0:
        plot_confusion(np.array(all_y_true), np.array(all_y_pred),
                       num_classes, title="Cross-Validation Confusion")
    else:
        print("No valid validation predictions to plot confusion matrix.")

    # 2. Retrain on full train set 
    print("\nRetraining on full training set...")
    clf = clone(base_clf)
    clf.fit(X_train, y_train)

    # 3. Evaluate on held-out test set 
    print("\nEvaluating on held-out test set...")
    y_pred_test = clf.predict(X_test)
    acc_test = accuracy_score(y_test, y_pred_test) * 100
    print(f"Final Test Accuracy: {acc_test:.2f}%")

    print("Support Vectors per class:", clf.named_steps['svc'].n_support_)
    print("Unique predicted labels:", np.unique(y_pred_test))

    plot_confusion(y_test, y_pred_test, num_classes, title="Test Confusion Matrix")


if __name__ == "__main__":
    main()
