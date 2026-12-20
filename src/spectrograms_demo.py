import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

# 1. Load the exact same IRMAS audio file
audio_path = "data/IRMAS/IRMAS-TrainingData/cel/008__[cel][nod][cla]0058__1.wav"
audio, sr = librosa.load(audio_path, sr=None, mono=True)

# 2. Compute the Short-Time Fourier Transform (STFT)
# n_fft=2048: number of samples in each frame (window size)
# hop_length=512: how many samples to slide forward for the next frame
stft_result = librosa.stft(audio, n_fft=2048, hop_length=512)

# 3. Convert complex values to magnitudes, then to Decibels (dB)
# ref=np.max sets the loudest point in this clip to 0 dB
spectrogram = np.abs(stft_result)
spectrogram_db = librosa.amplitude_to_db(spectrogram, ref=np.max)

# 4. Plot the spectrogram
plt.figure(figsize=(12, 5))
librosa.display.specshow(
    spectrogram_db,
    sr=sr,
    hop_length=512,
    x_axis="time",
    y_axis="hz"
)
plt.colorbar(format="%+2.0f dB")
plt.title("STFT Spectrogram of Real IRMAS Audio")
plt.ylim(0, 5000)  # Focus on 0 - 5000 Hz just like our FFT plot
plt.tight_layout()
plt.show()