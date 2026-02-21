"""
Dataset Generator for Tap Segments (v5, from float-preprocessed NPZ)

- Loads NPZ tap files (audio + pressure)
- Handles manual or automatic random splits
- Assigns numeric labels per NPZ file
- Generates short-time spectrogram features per tap
- Stores sampling rate, start/end timestamps, and ragged arrays
"""

import numpy as np
import librosa, librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
import random

# CONFIG 

DATA_DIR = Path("data_path_here")
OUT_DIR = Path("output_path_here")
OUT_DIR.mkdir(exist_ok=True, parents=True)

RANDOM_SEED = 42
TRAIN_SPLIT = 0.8
VISUALIZE = True

LABEL_MAP = {
    "gel2": 0,
    "gel3": 1,
}

# Spectrogram config
N_FFT = 256
HOP_STFT = 64
WIN_SECS = 0.25
HOP_SECS = 0.125



def load_npz(path):
    return np.load(path, allow_pickle=True)


def extract_logspec(audio_win: np.ndarray, sr: int):
    """Return log-magnitude spectrogram."""
    # ensure float
    if not np.issubdtype(audio_win.dtype, np.floating):
        audio_win = audio_win.astype(np.float32)
    X = librosa.stft(audio_win, n_fft=N_FFT, hop_length=HOP_STFT, center=True)
    logmag = np.log(np.abs(X) + 1e-8)
    return logmag  # (F, T)


def slice_and_extract(audio: np.ndarray, sr: int):
    """Generate list of log-specs for overlapping windows."""
    win_len = int(WIN_SECS * sr)
    hop_len = int(HOP_SECS * sr)
    specs = []
    for start in range(0, max(len(audio) - win_len, 1), hop_len):
        win = audio[start:start + win_len]
        if len(win) < win_len:
            win = np.pad(win, (0, win_len - len(win)))
        specs.append(extract_logspec(win, sr))
    return specs


def visualize_random_spectrogram(spec, sr, title="Example Spectrogram"):
    plt.figure(figsize=(5, 3))
    librosa.display.specshow(spec, sr=sr, hop_length=HOP_STFT,
                             x_axis='time', y_axis='linear', cmap='magma')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()
    plt.show()


def gather_segments(file_path, indices, label):
    data = load_npz(file_path)
    fs = int(data["fs"])
    n_taps = len(data["audio_segments"])
    valid_idx = [i for i in indices if 0 <= i < n_taps]

    audio_out, pressure_out, time_out = [], [], []
    start_s, end_s, specs = [], [], []
    labels = [label] * len(valid_idx)

    for i in valid_idx:
        a = np.array(data["audio_segments"][i], dtype=np.float32)
        p = data["pressure_segments"][i]
        t = data["time_segments"][i]
        audio_out.append(a)
        pressure_out.append(p)
        time_out.append(t)
        start_s.append(float(data["start_s"][i]) if "start_s" in data else float(t[0]))
        end_s.append(float(data["end_s"][i]) if "end_s" in data else float(t[-1]))
        specs.append(slice_and_extract(a, fs))

    return audio_out, pressure_out, time_out, start_s, end_s, labels, fs, specs


def auto_split(n_taps, skip=None, ratio=0.8, seed=42):
    skip = skip or []
    all_idx = [i for i in range(n_taps) if i not in skip]
    random.seed(seed)
    random.shuffle(all_idx)
    n_train = int(len(all_idx) * ratio)
    return all_idx[:n_train], all_idx[n_train:]


def to_obj_array(lst):
    arr = np.empty(len(lst), dtype=object)
    arr[:] = lst
    return arr


def combine_and_save(train, test, out_dir):
    np.savez_compressed(
        out_dir / "train.npz",
        audio_segments=to_obj_array(train["audio"]),
        pressure_segments=to_obj_array(train["pressure"]),
        time_segments=to_obj_array(train["time"]),
        spectrogram_features=to_obj_array(train["specs"]),
        labels=np.array(train["labels"], dtype=int),
        start_s=np.array(train["start"], dtype=float),
        end_s=np.array(train["end"], dtype=float),
        fs=np.array(train["fs"], dtype=float),
    )
    np.savez_compressed(
        out_dir / "test.npz",
        audio_segments=to_obj_array(test["audio"]),
        pressure_segments=to_obj_array(test["pressure"]),
        time_segments=to_obj_array(test["time"]),
        spectrogram_features=to_obj_array(test["specs"]),
        labels=np.array(test["labels"], dtype=int),
        start_s=np.array(test["start"], dtype=float),
        end_s=np.array(test["end"], dtype=float),
        fs=np.array(test["fs"], dtype=float),
    )
    print(f"Saved train/test datasets → {out_dir}")


def main():
    random.seed(RANDOM_SEED)
    train = {"audio": [], "pressure": [], "time": [], "labels": [],
             "start": [], "end": [], "fs": [], "specs": []}
    test = {k: [] for k in train}

    for npz_path in sorted(DATA_DIR.glob("*.npz")):
        fname = npz_path.name
        label_str = next((k for k in LABEL_MAP if k in fname), None)
        label = LABEL_MAP.get(label_str, -1)

        data = load_npz(npz_path)
        n_taps = len(data["audio_segments"])

        if fname in SELECTION:
            sel = SELECTION[fname]
            train_idx = sel.get("train", [])
            test_idx = sel.get("test", [])
            skip = sel.get("skip", [])
        else:
            skip = []
            train_idx, test_idx = auto_split(n_taps, skip, TRAIN_SPLIT, RANDOM_SEED)

        ta, tp, tt, ts, te, tl, fs, tspec = gather_segments(npz_path, train_idx, label)
        for k, v in zip(["audio","pressure","time","start","end","labels","fs","specs"],
                        [ta,tp,tt,ts,te,tl,[fs]*len(ta),tspec]):
            train[k] += v

        ta, tp, tt, ts, te, tl, fs, tspec = gather_segments(npz_path, test_idx, label)
        for k, v in zip(["audio","pressure","time","start","end","labels","fs","specs"],
                        [ta,tp,tt,ts,te,tl,[fs]*len(ta),tspec]):
            test[k] += v

        print(f"{fname:<30} → label={label} | train={len(train_idx)}, test={len(test_idx)}")

    combine_and_save(train, test, OUT_DIR)

    if VISUALIZE and len(train["specs"]) > 0:
        i = random.randint(0, len(train["specs"]) - 1)
        if len(train["specs"][i]) > 0:
            visualize_random_spectrogram(train["specs"][i][0],
                                         sr=int(train["fs"][i]),
                                         title="Diagnostic Spectrogram Example")


if __name__ == "__main__":
    main()
