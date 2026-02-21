"""
Simple NPZ File Checker (v2)
Loads NPZ files with keys like:
['trial_name', 'fs', 'tap_centers', 'start_s', 'end_s',
 'audio_segments', 'pressure_segments', 'pressure_norm_segments', 'time_segments']

Plots:
- Top: Audio spectrogram (magnitude)
- Bottom: Pressure trace
Both share the same time axis.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
from pathlib import Path

# Define colors and transparency
import matplotlib.cm as cm
import matplotlib.colors as mcolors


def load_npz_file(npz_path):
    """Load NPZ file and print available keys."""
    data = np.load(npz_path, allow_pickle=True)
    print(f"Loaded: {npz_path}")
    print("Keys:", list(data.keys()))
    return data


def plot_data(data, idx=0):
    """Plot spectrogram and pressure for a given tap index."""
    # Extract fields
    audio_seg = data["audio_segments"][idx]
    pressure_seg = data["pressure_segments"][idx]
    sr = int(data["fs"])
    time_seg = data["time_segments"][idx]  # time vector already included

    print(audio_seg.shape)
    print(pressure_seg.shape)
    print(time_seg.shape)
    print(sr)

    # Plot time series audio on the same absolute time base as pressure
    t0 = float(time_seg[0]) if time_seg.size > 0 else 0.0
    audio_t = t0 + (np.arange(len(audio_seg)) / sr)

    # Plot 
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True,
        gridspec_kw={'height_ratios': [2, 1]}
    )

    # Plot audio time series (waveform)
    ax1.plot(audio_t, audio_seg, color="tab:blue", lw=1)
    ax1.set_ylabel("Amplitude")
    ax1.set_title(f"Audio Waveform — Tap {idx}")

    # Pressure
    ax2.plot(time_seg, pressure_seg, color="tab:red", lw=1.2)
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Pressure [kPa]")
    ax2.set_title("Pressure Signal")

    plt.tight_layout()
    plt.show()


def plot_all_taps(data, max_plots=None):
    """Plot *all* taps (segments) in a single plot:
    - Overlay all audio waveforms (aligned to absolute time)
    - Overlay all pressure traces
    - Overlay all spectrograms (as transparently as possible)
    This gives a composite view in one figure.
    """
    sr = int(data["fs"]) if "fs" in data else int(data.get("fs", 8000))
    audio_segments = data["audio_segments"]
    pressure_segments = data["pressure_segments"]
    time_segments = data["time_segments"]

    num_taps = len(audio_segments)
    limit = num_taps if max_plots is None else min(max_plots, num_taps)

    colors = cm.get_cmap('tab10', limit)
    alpha_wave = 0.55
    alpha_press = 0.6
    alpha_spec = 0.33

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(12, 9), sharex=True,
        gridspec_kw={'height_ratios': [1.2, 1, 1.5]}
    )

    for idx in range(limit):
        audio_seg = audio_segments[idx]
        pressure_seg = pressure_segments[idx]
        time_seg = time_segments[idx]

        color = colors(idx)

        # Align time
        t0 = float(time_seg[0]) if time_seg.size > 0 else 0.0
        audio_t = t0 + (np.arange(len(audio_seg)) / sr)

        # Audio waveform overlay
        ax1.plot(audio_t, audio_seg, color=color, alpha=alpha_wave, lw=1, label=f'Tap {idx+1}' if idx < 10 else None)

        # Pressure overlay
        ax2.plot(time_seg, pressure_seg, color=color, alpha=alpha_press, lw=1.2)

        # Spectrogram overlay

        f, t_spec, Sxx = spectrogram(audio_seg, fs=sr, nperseg=256, noverlap=128)
        Sxx_db = 10 * np.log10(Sxx + 1e-10)
        t_spec_abs = t0 + t_spec

        # To overlay, set alpha. Reduce vmin so overlapping are visible.
        im = ax3.pcolormesh(
            t_spec_abs,
            f,
            Sxx_db,
            shading="auto",
            cmap="magma",
            vmin=-90,
            vmax=40,
            # alpha=alpha_spec
        )

    # Finalize
    ax1.set_ylabel("Amplitude")
    ax1.set_title(f"All Audio Waveforms (n={limit})")
    ax1.legend(loc="upper right", fontsize="small", frameon=True)
    ax2.set_ylabel("Pressure [kPa]")
    ax2.set_title("All Pressure Signals")
    ax3.set_ylabel("Frequency (Hz)")
    ax3.set_xlabel("Time [s]")
    ax3.set_title("All Audio Spectrograms")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Example usage
    npz_file = Path("./data/251028/tissue/tap_segments/npz/mic_hudson_pork.npz")

    data = load_npz_file(npz_file)

    # Choose which tap index to visualize
    idx_to_plot = 5
    plot_data(data, idx_to_plot)

    plot_all_taps(data)
