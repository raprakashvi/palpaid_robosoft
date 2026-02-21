import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.io import wavfile
from scipy.signal import spectrogram, find_peaks

#CONFIG
DATA_DIR = "data_path_here"
OUT_DIR = "output_path_here"
WINDOW_SEC = 5.0
ROLL_WINDOW = 30
MERGE_TOL = 5.0
AMP_MIN_FRAC = 0.15
PROMINENCE = 0.03
MIN_WIDTH = 1


os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(Path(OUT_DIR) / "npz", exist_ok=True)
os.makedirs(Path(OUT_DIR) / "plots", exist_ok=True)


def detect_taps(time, pressure):
    """Detect taps using find_peaks with prominence and width filters."""
    p_norm = (pressure - np.min(pressure)) / (np.max(pressure) - np.min(pressure))
    baseline = pd.Series(p_norm).rolling(ROLL_WINDOW, center=True, min_periods=1).mean()

    peaks, props = find_peaks(p_norm, prominence=PROMINENCE, width=MIN_WIDTH)
    tap_times = time[peaks]
    tap_amps = p_norm[peaks]
    tap_prom = props.get("prominences", np.ones_like(peaks))

    # filter by amplitude
    amp_thresh = np.max(p_norm) * AMP_MIN_FRAC
    valid = tap_amps >= amp_thresh
    tap_times, tap_amps, tap_prom = tap_times[valid], tap_amps[valid], tap_prom[valid]

    # merge within MERGE_TOL
    merged_times, merged_amps = [], []
    if len(tap_times) > 0:
        current = (tap_times[0], tap_amps[0], tap_prom[0])
        for t, a, pr in zip(tap_times[1:], tap_amps[1:], tap_prom[1:]):
            if t - current[0] < MERGE_TOL:
                if pr > current[2]:
                    current = (t, a, pr)
            else:
                merged_times.append(current[0])
                merged_amps.append(current[1])
                current = (t, a, pr)
        merged_times.append(current[0])
        merged_amps.append(current[1])

    return np.array(merged_times), np.array(merged_amps), p_norm, baseline


def process_pair(csv_path, wav_path):
    print(f"Processing {csv_path.name}")

    # Load pressure data
    df = pd.read_csv(csv_path)
    if "elapsed_s" in df.columns:
        df["time_s"] = df["elapsed_s"] - df["elapsed_s"].iloc[0]
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["time_s"] = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()
    time, pressure = df["time_s"].values, df["pres_hPa"].values

    # Detect taps
    tap_times, tap_amps, p_norm, baseline = detect_taps(time, pressure)
    tap_windows = [(max(t - WINDOW_SEC, 0), t + WINDOW_SEC) for t in tap_times]

    # Load audio
    fs, audio = wavfile.read(wav_path)
    audio = audio.astype(np.float32)
    # print("audio dtype (after conversion): ", audio.dtype)

    # Lists to store per-tap data
    audio_segments, pressure_segments, pressure_norm_segments, time_segments = [], [], [], []
    start_s, end_s = [], []

    # Extract segments for each tap
    for (start, end) in tap_windows:
        mask = (time >= start) & (time <= end)
        if not np.any(mask):
            continue

        seg_time = time[mask]
        seg_start = float(seg_time[0])
        seg_end = float(seg_time[-1])

        s_idx = int(np.floor(seg_start * fs))
        e_idx = int(min(np.ceil(seg_end * fs), len(audio)))

        audio_segments.append(audio[s_idx:e_idx])
        pressure_segments.append(pressure[mask])
        pressure_norm_segments.append(p_norm[mask])
        time_segments.append(seg_time)
        start_s.append(seg_start)
        end_s.append(seg_end)
        # print("start and end time: ", seg_start- seg_end)

    # Save one npz per trial
    trial_name = wav_path.stem
    npz_path = Path(OUT_DIR) / "npz" / f"{trial_name}.npz"
    np.savez(
        npz_path,
        trial_name=trial_name,
        fs=fs,
        tap_centers=tap_times,
        start_s=start_s,
        end_s=end_s,
        audio_segments=np.array(audio_segments, dtype=object),
        pressure_segments=np.array(pressure_segments, dtype=object),
        pressure_norm_segments=np.array(pressure_norm_segments, dtype=object),
        time_segments=np.array(time_segments, dtype=object),
    
    )

    # Plot overview (pressure + spectrogram)
    f, t_spec, Sxx = spectrogram(audio, fs=fs, nperseg=512, noverlap=256)
    Sxx_db = 10 * np.log10(Sxx + 1e-10)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                           gridspec_kw={'height_ratios': [2, 1.5]})

    # Pressure plot
    ax[0].plot(time, p_norm, label="Normalized Pressure", color="#1f77b4")
    ax[0].plot(time, baseline, "--", label="Baseline", color="#ff7f0e")
    for (start, end) in tap_windows:
        ax[0].axvspan(start, end, color="red", alpha=0.15)
    ax[0].scatter(tap_times, np.interp(tap_times, time, p_norm),
                  color="red", s=40, label="Detected Taps")
    for i, (t, a) in enumerate(zip(tap_times, tap_amps), start=1):
        ax[0].text(t, a + 0.03, f"#{i}", ha="center", va="bottom",
                   fontsize=9, color="black", fontweight="bold")
    ax[0].set_ylabel("Normalized Pressure")
    ax[0].set_title(f"{csv_path.stem} — Detected Taps: {len(tap_times)}")
    ax[0].legend(loc="upper right")

    # Spectrogram plot
    im = ax[1].pcolormesh(t_spec, f, Sxx_db, shading="auto", cmap="magma", vmin=-90, vmax=40)
    for (start, end) in tap_windows:
        ax[1].axvspan(start, end, color="cyan", alpha=0.25)
    ax[1].set_ylabel("Frequency (Hz)")
    ax[1].set_xlabel("Time (s)")
    fig.colorbar(im, ax=ax[1], label="Power (dB)")

    plt.tight_layout()
    plot_path = Path(OUT_DIR) / "plots" / f"{csv_path.stem}_overview.png"
    plt.savefig(plot_path, dpi=200)
    plt.close(fig)

    print(f"{len(tap_times)} taps saved in {npz_path.name} | Plot: {plot_path.name}")


#Main loop 
for csv_file in Path(DATA_DIR).glob("pt_*.csv"):
    wav_file = Path(DATA_DIR) / csv_file.name.replace("pt_", "mic_").replace(".csv", ".wav")
    if wav_file.exists():
        process_pair(csv_file, wav_file)
    else:
        print(f"Missing audio for {csv_file.name}")
