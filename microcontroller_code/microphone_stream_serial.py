#!/usr/bin/env python3
import serial, time, sys, csv, struct
import numpy as np
import wave
from datetime import datetime
import os

#CONFIG 
sample_rate = 8000
port = '/dev/ttyACM0'
baudrate = 921600
output_folder = "output_path_here" 
os.makedirs(output_folder, exist_ok=True)
output_file = output_folder + 'mic.wav'
press_file = output_folder + 'pt.csv'
max_recording_seconds = None #None → record until Ctrl+C
read_chunk_bytes = 4096
buffer_secs = 2
ENABLE_PLOT = False #<-- Toggle real-time plots


HEADER = 0xAA55
FOOTER = 0x55AA
FRAME_FMT = '<Hff512hH'
FRAME_SIZE = struct.calcsize(FRAME_FMT)

#Optional plotting setup
if ENABLE_PLOT:
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    plt.ion()
    fig, (ax_spec, ax_press) = plt.subplots(2, 1, figsize=(8, 6),
                                            gridspec_kw={'height_ratios': [2, 1]})
    audio_buffer = np.zeros(buffer_secs * sample_rate, dtype=np.int16)
    NFFT, noverlap = 256, 128
    im = colorbar = last_shape = None
    press_hist, temp_hist, time_hist = [], [], []

    def update_spectrogram(new_audio):
        global audio_buffer, im, last_shape, colorbar
        if new_audio.size == 0: return
        L = new_audio.size
        if L >= audio_buffer.size:
            audio_buffer[:] = new_audio[-audio_buffer.size:]
        else:
            audio_buffer = np.roll(audio_buffer, -L)
            audio_buffer[-L:] = new_audio
        f, t, Sxx = spectrogram(audio_buffer, fs=sample_rate,
                                nperseg=NFFT, noverlap=noverlap)
        Sxx_dB = 10 * np.log10(Sxx + 1e-8)
        vmin, vmax = -80, 0
        if im is None or Sxx.shape != last_shape:
            ax_spec.cla()
            im = ax_spec.imshow(Sxx_dB, aspect='auto', origin='lower',
                                extent=[max(0, t[-1]-buffer_secs), t[-1], f[0], f[-1]],
                                cmap='magma', vmin=vmin, vmax=vmax)
            ax_spec.set_xlabel('Time (s)')
            ax_spec.set_ylabel('Frequency (Hz)')
            ax_spec.set_title('Real-Time Spectrogram')
            if colorbar: colorbar.remove()
            colorbar = fig.colorbar(im, ax=ax_spec, format='%+2.0f dB')
            colorbar.set_label('Intensity [dB]')
            last_shape = Sxx.shape
        else:
            im.set_data(Sxx_dB)

    def update_pressure_plot(temp, pres, elapsed):
        press_hist.append(pres)
        temp_hist.append(temp)
        time_hist.append(elapsed)
        ax_press.cla()
        ax_press.plot(time_hist, press_hist, color='tab:blue', label='Pressure (hPa)')
        ax2 = ax_press.twinx()
        ax2.plot(time_hist, temp_hist, color='tab:red', label='Temp (°C)')
        ax_press.set_xlabel('Time (s)')
        ax_press.set_ylabel('Pressure (hPa)', color='tab:blue')
        ax2.set_ylabel('Temp (°C)', color='tab:red')
        ax_press.set_title('Pressure / Temperature')
        ax_press.grid(True, alpha=0.3)
        plt.pause(0.001)
else:
    def update_spectrogram(_): pass
    def update_pressure_plot(_, __, ___): pass

#Serial 
print(f"Opening serial port {port} at {baudrate} baud...")
try:
    ser = serial.Serial(port=port, baudrate=baudrate, timeout=0.05)
    print("Serial port opened successfully")
except Exception as e:
    print(f"Error opening serial port: {e}")
    import serial.tools.list_ports
    ports = [p.device for p in serial.tools.list_ports.comports()]
    print(f"Available ports: {ports}")
    sys.exit(1)

# WAV/CSV 
wf = wave.open(output_file, 'wb')
wf.setnchannels(1)
wf.setsampwidth(2)
wf.setframerate(sample_rate)

csv_f = open(press_file, "w", newline="")
csv_writer = csv.DictWriter(csv_f, fieldnames=["timestamp","temp_C","pres_hPa"])
csv_writer.writeheader()

# Utility 
def find_header(buf: bytearray) -> int:
    marker = struct.pack('<H', HEADER)
    return buf.find(marker)

# Main Loop 
buffer = bytearray()
start_time = time.time()
frames_ok = frames_bad = 0
total_samples = 0

print(f"Recording ({'∞' if max_recording_seconds is None else max_recording_seconds}s)... Press Ctrl+C to stop")

try:
    while True:
        if max_recording_seconds is not None and (time.time() - start_time >= max_recording_seconds):
            print(f"\nReached {max_recording_seconds}s")
            break

        data = ser.read(4096)
        if data:
            buffer.extend(data)

        made_progress = True
        while made_progress:
            made_progress = False
            idx = find_header(buffer)
            if idx == -1:
                if len(buffer) > 1:
                    del buffer[:-1]
                continue

            if idx > 0:
                del buffer[:idx]

            if len(buffer) < FRAME_SIZE:
                break

            footer_val = struct.unpack_from('<H', buffer, FRAME_SIZE-2)[0]
            if footer_val != FOOTER:
                frames_bad += 1
                del buffer[0:1]
                made_progress = True
                continue

            header, temp, pres, *rest = struct.unpack_from(FRAME_FMT, buffer)
            if header != HEADER:
                frames_bad += 1
                del buffer[0:1]
                made_progress = True
                continue

            audio = np.array(rest[:-1], dtype=np.int16)
            del buffer[:FRAME_SIZE]
            frames_ok += 1
            total_samples += audio.size

            # Save outputs
            wf.writeframes(audio.tobytes())
            csv_writer.writerow({
                "timestamp": datetime.now().isoformat(),
                "temp_C": float(temp),
                "pres_hPa": float(pres)
            })

            elapsed = time.time() - start_time
            update_spectrogram(audio)
            update_pressure_plot(temp, pres, elapsed)

            made_progress = True

        elapsed = time.time() - start_time
        sys.stdout.write(f"\rTime: {elapsed:5.2f}s  |  Samples: {total_samples:9d}  |  OK: {frames_ok:6d}  Bad: {frames_bad:6d}")
        sys.stdout.flush()

except KeyboardInterrupt:
    print("\nStopped by user")

wf.close()
csv_f.close()
ser.close()
if ENABLE_PLOT:
    import matplotlib.pyplot as plt
    plt.ioff()
    plt.show()

print(f"\nAudio saved to {output_file}")
print(f"Pressure/Temp saved to {press_file}")
print(f"Total recorded: {total_samples/sample_rate:.2f}s audio")
