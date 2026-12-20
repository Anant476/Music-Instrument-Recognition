import librosa
import numpy as np
import matplotlib.pyplot as plt

audio_path = "data/IRMAS/IRMAS-TrainingData/cel/008__[cel][nod][cla]0058__1.wav"

# Load the audio
audio, sampling_rate = librosa.load(
    audio_path,
    sr=None,
    mono=True
)

# Basic information
duration = len(audio) / sampling_rate

print("Sampling Rate:", sampling_rate)
print("Number of Samples:", len(audio))
print("Duration:", duration, "seconds")
print("Array Shape:", audio.shape)
print("Minimum Amplitude:", np.min(audio))
print("Maximum Amplitude:", np.max(audio))

# Create time values for the x-axis
time = np.arange(len(audio)) / sampling_rate

# Plot waveform
plt.figure(figsize=(12, 4))
plt.plot(time, audio)
plt.title("Real Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()
