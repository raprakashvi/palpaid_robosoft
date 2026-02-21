
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import spectrogram, find_peaks
from scipy.ndimage import uniform_filter1d

#CONFIG 
output_folder = "output_path_here"  # change this if needed
AUDIO_FILE = output_folder + "mic.wav" # change to your audio file name
PRESS_FILE = output_folder+ "pt.csv" # change to your pressure file name
INCLUDE_TEMP = False # set False to hide temperature axis
SAVE_FIG = True # set True to export as PNG
OUT_FIG = output_folder + "summary.png"

# Event detection thresholds
PRESSURE_THRESHOLD = 5 # hPa change threshold for pressure events
AUDIO_THRESHOLD = 10.0 # dB change threshold for audio events
EVENT_WINDOW_SIZE = 50 # samples for smoothing/derivative calculation
MIN_EVENT_DISTANCE = 1.0 # minimum seconds between events

# Load audio 
try:
    sr, audio = wavfile.read(AUDIO_FILE)
    audio = audio.astype(np.float32)
    duration = len(audio) / sr
    print(f"Loaded {AUDIO_FILE}: {duration:.2f}s, {sr} Hz")
except Exception as e:
    print(f"Could not read WAV file: {e}")
    exit(1)

# Load pressure/temp 
try:
    df = pd.read_csv(PRESS_FILE)
    if not all(col in df.columns for col in ["temp_C", "pres_hPa"]):
        raise ValueError("Missing 'temp_C' or 'pres_hPa' column in CSV.")
    pres = df["pres_hPa"].to_numpy()
    temp = df["temp_C"].to_numpy()
    print(f"Loaded {len(pres)} samples from {PRESS_FILE}")
except Exception as e:
    print(f"Could not read CSV: {e}")
    exit(1)

# Compute spectrogram 
f, t_spec, Sxx = spectrogram(audio, fs=sr, nperseg=512, noverlap=256)
Sxx_dB = 10 * np.log10(Sxx + 1e-8)

# Time alignment 
t_audio = np.arange(len(audio)) / sr
t_pres = np.linspace(0, t_audio[-1], len(pres))
total_time = max(t_audio[-1], t_pres[-1])

# Event Detection Functions 
def detect_pressure_events(pressure_data, time_data, threshold=PRESSURE_THRESHOLD, 
                          window_size=EVENT_WINDOW_SIZE, min_distance=MIN_EVENT_DISTANCE):
    """
    Detect pressure events based on rate of change.
    Returns event times and magnitudes.
    """
    # Smooth the pressure data
    smoothed_pres = uniform_filter1d(pressure_data, size=window_size)
    
    # Calculate derivative (rate of change)
    dt = np.diff(time_data)
    dpres_dt = np.diff(smoothed_pres) / dt
    
    #Find peaks in absolute derivative
    peaks, properties = find_peaks(np.abs(dpres_dt), 
                                 height=threshold,
                                 distance=int(min_distance / np.mean(dt)))
    
    # Convert peak indices to times
    event_times = time_data[peaks]
    event_magnitudes = np.abs(dpres_dt[peaks])
    
    return event_times, event_magnitudes

def detect_audio_events(audio_data, sample_rate, threshold=AUDIO_THRESHOLD,
                       window_size=EVENT_WINDOW_SIZE, min_distance=MIN_EVENT_DISTANCE):
    """
    Detect audio events based on RMS energy changes.
    Returns event times and magnitudes.
    """
    # Calculate RMS energy in sliding windows
    window_samples = int(window_size * sample_rate / 1000) # Convert to samples
    if window_samples < 1:
        window_samples = 1
    
    # Calculate RMS energy
    rms_energy = []
    for i in range(0, len(audio_data) - window_samples, window_samples):
        window = audio_data[i:i + window_samples]
        rms = np.sqrt(np.mean(window**2))
        rms_energy.append(rms)
    
    rms_energy = np.array(rms_energy)
    time_rms = np.arange(len(rms_energy)) * window_samples / sample_rate
    
    #Convert to dB
    rms_db = 20 * np.log10(rms_energy + 1e-8)
    
    #Calculate derivative (rate of change)
    drms_db_dt = np.diff(rms_db)
    
    # Find peaks in absolute derivative
    peaks, properties = find_peaks(np.abs(drms_db_dt),
                                 height=threshold,
                                 distance=int(min_distance * sample_rate / window_samples))
    
    # Convert peak indices to times
    event_times = time_rms[peaks]
    event_magnitudes = np.abs(drms_db_dt[peaks])
    
    return event_times, event_magnitudes

# Detect Events 
print("Detecting events...")
pressure_events, pressure_magnitudes = detect_pressure_events(pres, t_pres)
audio_events, audio_magnitudes = detect_audio_events(audio, sr)

print(f"Found {len(pressure_events)} pressure events")
print(f"Found {len(audio_events)} audio events")

# Combine all events for visualization
all_events = np.concatenate([pressure_events, audio_events])
event_types = ['Pressure'] * len(pressure_events) + ['Audio'] * len(audio_events)
event_magnitudes_all = np.concatenate([pressure_magnitudes, audio_magnitudes])

# Style 
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelweight": "bold",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "legend.frameon": True,
    "legend.framealpha": 0.9,
})

def create_original_plot():
    """Create the original plot without event detection"""
    fig, (ax_spec, ax_press) = plt.subplots(
        2, 1, figsize=(10, 7),
        gridspec_kw={'height_ratios': [1.3, 1]},
        sharex=True
    )
    
    # Spectrogram 
    pcm = ax_spec.pcolormesh(t_spec, f, Sxx_dB, shading='gouraud', cmap='magma')
    ax_spec.set_ylabel("Frequency [Hz]")
    ax_spec.set_title("Spectrogram (Power in dB)")
    ax_spec.set_ylim(0, sr / 2)
    ax_spec.set_xlim(0, total_time)
    
    # Place colorbar *below* the spectrogram to preserve alignment
    cbar = fig.colorbar(pcm, ax=ax_spec, orientation="horizontal",
                        fraction=0.046, pad=0.08)
    cbar.set_label("Intensity [dB]")
    
    # Pressure (and optional Temp) 
    ax_press.plot(t_pres, pres, color="#000000", lw=1.8, label="Pressure (hPa)")
    ax_press.set_xlabel("Time [s]")
    ax_press.set_ylabel("Pressure [hPa]", color="#000000")
    ax_press.tick_params(axis='y', labelcolor="#000000")
    ax_press.grid(False)
    
    if INCLUDE_TEMP:
        ax2 = ax_press.twinx()
        ax2.plot(t_pres, temp, color="#d62828", lw=1.6, label="Temp (°C)")
        ax2.set_ylabel("Temperature [°C]", color="#d62828")
        ax2.tick_params(axis='y', labelcolor="#d62828")
        lines, labels = ax_press.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax_press.legend(lines + lines2, labels + labels2, loc="upper right")
    else:
        ax_press.legend(loc="upper right")
    
    ax_press.set_title("Pressure and Temperature Over Time" if INCLUDE_TEMP else "Pressure Over Time")
    ax_press.set_xlim(0, total_time)
    
    plt.tight_layout(pad=2.0)
    return fig

def create_event_plot():
    """Create the plot with event detection"""
    fig, (ax_spec, ax_press) = plt.subplots(
        2, 1, figsize=(10, 7),
        gridspec_kw={'height_ratios': [1.3, 1]},
        sharex=True
    )
    
    # Spectrogram 
    pcm = ax_spec.pcolormesh(t_spec, f, Sxx_dB, shading='gouraud', cmap='magma')
    ax_spec.set_ylabel("Frequency [Hz]")
    ax_spec.set_title("Spectrogram (Power in dB) with Event Detection")
    ax_spec.set_ylim(0, sr / 2)
    ax_spec.set_xlim(0, total_time)
    
    # Add event markers to spectrogram
    for i, (event_time, event_type) in enumerate(zip(all_events, event_types)):
        color = '#ff4444' if event_type == 'Pressure' else '#44ff44'
        ax_spec.axvline(x=event_time, color=color, alpha=0.8, linewidth=2, linestyle='--')
        # Add event labels (only for first few to avoid clutter)
        if i < 5:
            ax_spec.text(event_time, sr/2 * 0.9, f'{event_type}', 
                        rotation=90, ha='right', va='top', 
                        color=color, fontweight='bold', fontsize=8)
    
    # Place colorbar *below* the spectrogram to preserve alignment
    cbar = fig.colorbar(pcm, ax=ax_spec, orientation="horizontal",
                        fraction=0.046, pad=0.08)
    cbar.set_label("Intensity [dB]")
    
    # Pressure (and optional Temp) 
    ax_press.plot(t_pres, pres, color="#000000", lw=1.8, label="Pressure (hPa)")
    ax_press.set_xlabel("Time [s]")
    ax_press.set_ylabel("Pressure [hPa]", color="#000000")
    ax_press.tick_params(axis='y', labelcolor="#000000")
    ax_press.grid(False)
    
    # Add pressure event markers
    for event_time, event_type in zip(all_events, event_types):
        if event_type == 'Pressure':
            ax_press.axvline(x=event_time, color='#ff4444', alpha=0.8, linewidth=2, linestyle='--')
    
    if INCLUDE_TEMP:
        ax2 = ax_press.twinx()
        ax2.plot(t_pres, temp, color="#d62828", lw=1.6, label="Temp (°C)")
        ax2.set_ylabel("Temperature [°C]", color="#d62828")
        ax2.tick_params(axis='y', labelcolor="#d62828")
        lines, labels = ax_press.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax_press.legend(lines + lines2, labels + labels2, loc="upper right")
    else:
        ax_press.legend(loc="upper right")
    
    ax_press.set_title("Pressure and Temperature Over Time with Events" if INCLUDE_TEMP else "Pressure Over Time with Events")
    ax_press.set_xlim(0, total_time)
    
    # Add event legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#ff4444', linestyle='--', linewidth=2, label='Pressure Events'),
        Line2D([0], [0], color='#44ff44', linestyle='--', linewidth=2, label='Audio Events')
    ]
    ax_press.legend(handles=legend_elements, loc='upper left', fontsize=9)
    
    plt.tight_layout(pad=2.0)
    return fig

# Display Plots 
print("Creating original plot...")
fig_original = create_original_plot()
if SAVE_FIG:
    plt.savefig(OUT_FIG.replace("summary.png", "original.png"), dpi=300, bbox_inches="tight")
    print(f"Original figure saved to {OUT_FIG}")
plt.show()

print("Creating event detection plot...")
fig_events = create_event_plot()

if SAVE_FIG:
    plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    print(f"Event detection figure saved to {OUT_FIG}")

# Print event summary
print(f"\nEvent Detection Summary:")
print(f"Pressure events: {len(pressure_events)} (threshold: {PRESSURE_THRESHOLD} hPa/s)")
print(f"Audio events: {len(audio_events)} (threshold: {AUDIO_THRESHOLD} dB/s)")
if len(pressure_events) > 0:
    print(f"Pressure event times: {pressure_events}")
if len(audio_events) > 0:
    print(f"Audio event times: {audio_events}")

plt.show()
