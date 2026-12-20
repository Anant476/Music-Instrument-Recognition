import numpy as np
import matplotlib.pyplot as plt

# 1. Define the sampling rate
sampling_rate = 22050

# 2. Define the duration of audio
duration = 2

# 3. Generate time values
time = np.linspace(
    0,
    duration,
    int(sampling_rate * duration),
    endpoint=False
)

# 4. Define frequency
frequency = 880

# 5. Generate a sine wave
amplitude = 0.5

audio = amplitude * np.sin(
    2 * np.pi * frequency * time
)

# 6. Plot the waveform
plt.figure(figsize=(12, 4))

plt.plot(time, audio)

plt.title("440 Hz Sine Wave")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.grid()
plt.show()
