import numpy as np
import matplotlib.pyplot as plt
import librosa

# 1. Pick one real audio file from your IRMAS dataset
# Replace this path with the exact .wav file path you used in audio_loading.py
audio_path = "data/IRMAS/IRMAS-TrainingData/cel/008__[cel][nod][cla]0058__1.wav"

# 2. Load the audio at its original sampling rate, mono channel
audio, sr = librosa.load(audio_path, sr=None, mono=True)

# 3. Compute the Real FFT (converts time signal -> frequency components)
# Each value in fft_values is a complex number; np.abs() gets its strength (magnitude)
fft_values = np.fft.rfft(audio)
magnitudes = np.abs(fft_values)

# 4. Create the matching frequency labels (in Hz) for the X-axis
# d = 1.0 / sr is the time gap between two consecutive samples
frequencies = np.fft.rfftfreq(len(audio), d=1.0 / sr)

# 5. Plot the frequency spectrum
plt.figure(figsize=(12, 4))
plt.plot(frequencies, magnitudes)
plt.title("Frequency Spectrum (FFT) of Real IRMAS Audio")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.xlim(0, 5000)  # Focus on 0 - 5000 Hz where most instrument fundamentals & harmonics live
plt.grid()
plt.show()