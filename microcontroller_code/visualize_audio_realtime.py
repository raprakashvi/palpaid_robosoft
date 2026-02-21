import serial
import numpy as np
import wave
import time
import sys
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

sample_rate = 8000
port = '/dev/ttyACM0'
baudrate = 921600
output_file = 'output_path_here/mic.wav'
max_recording_seconds = 10 
chunk_size = 1024
buffer_secs = 2

samples_per_chunk = chunk_size // 2
buffer_samples = buffer_secs * sample_rate
audio_buffer = np.zeros(buffer_samples, dtype=np.int16)

print(f"Opening serial port {port} at {baudrate} baud...")
try:
    ser = serial.Serial(port=port, baudrate=baudrate, timeout=1)
    print("Serial port opened successfully")
except Exception as e:
    print(f"Error opening serial port: {e}")
    import serial.tools.list_ports
    ports = [p.device for p in serial.tools.list_ports.comports()]
    print(f"Available ports: {ports}")
    sys.exit(1)

wf = wave.open(output_file, 'wb')
wf.setnchannels(1)
wf.setsampwidth(2)
wf.setframerate(sample_rate)

print(f"Recording audio (max {max_recording_seconds}s)...")
print("Press Ctrl+C to stop recording")

plt.ion()
fig, ax = plt.subplots(figsize=(8, 4))
NFFT = 256
noverlap = 128
im = None
last_shape = None
colorbar = None

def update_spectrogram(new_audio):
    global audio_buffer, im, last_shape, colorbar

    audio_buffer = np.roll(audio_buffer, -len(new_audio))
    audio_buffer[-len(new_audio):] = new_audio

    if not np.any(audio_buffer):
        return

    f, t, Sxx = spectrogram(audio_buffer, fs=sample_rate, nperseg=NFFT, noverlap=noverlap)
    Sxx_dB = 10 * np.log10(Sxx + 1e-8)

    vmin = -80 # Lower = more contrast, usually -80 is good
    vmax = 0

    if im is None or Sxx.shape != last_shape:
        ax.cla()
        im = ax.imshow(Sxx_dB, aspect='auto', origin='lower',
                       extent=[max(0, t[-1] - buffer_secs), t[-1], f[0], f[-1]],
                       cmap='magma', vmin=vmin, vmax=vmax)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
        ax.set_title('Real-Time Spectrogram')
        ax.set_ylim(0, sample_rate // 2)
        ax.set_xlim(max(0, t[-1] - buffer_secs), t[-1])
        if colorbar:
            colorbar.remove()
        colorbar = fig.colorbar(im, ax=ax, format='%+2.0f dB')
        colorbar.set_label('Intensity [dB]')
        last_shape = Sxx.shape
    else:
        im.set_data(Sxx_dB)
        im.set_extent([max(0, t[-1] - buffer_secs), t[-1], f[0], f[-1]])
        ax.set_ylim(0, sample_rate // 2)
        ax.set_xlim(max(0, t[-1] - buffer_secs), t[-1])

    plt.pause(0.001)

start_time = time.time()
total_bytes = 0

try:
    while True:
        if max_recording_seconds and (time.time() - start_time >= max_recording_seconds):
            print(f"\nReached maximum recording time of {max_recording_seconds} seconds")
            break

        data = ser.read(chunk_size)
        if data:
            wf.writeframes(data)
            total_bytes += len(data)
            audio_chunk = np.frombuffer(data, dtype=np.int16)
            update_spectrogram(audio_chunk)
            elapsed = time.time() - start_time
            print(f"\rRecording: {elapsed:.1f}s - {total_bytes} bytes", end="")
        else:
            print("\rWaiting for data...", end="")
except KeyboardInterrupt:
    print("\nRecording stopped by user")

wf.close()
ser.close()
plt.ioff()
plt.show()

print(f"\nRecording complete! Saved to {output_file}")
print(f"Total recorded: {total_bytes} bytes ({total_bytes//2} samples)")
