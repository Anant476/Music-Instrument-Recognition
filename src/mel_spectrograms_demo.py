import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

# 1. Load the exact same IRMAS audio file
audio_path = "data/IRMAS/IRMAS-TrainingData/cel/008__[cel][nod][cla]0058__1.wav"
audio, sr = librosa.load(audio_path, sr=None, mono=True)

# 2. Define Mel-spectrogram parameters explicitly
n_fft = 2048
hop_length = 512
n_mels = 128

# 3. Compute the Mel-scaled POWER spectrogram
# Internally, Librosa does STFT -> squares magnitudes (power) -> applies Mel filterbank
mel_spec = librosa.feature.melspectrogram(
    y=audio,
    sr=sr,
    n_fft=n_fft,
    hop_length=hop_length,
    n_mels=n_mels
)

# 4. Convert power to decibels (log-Mel-spectrogram)
mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

print("Mel-spectrogram shape (n_mels, time_frames):", mel_spec_db.shape)

# 5. Plot the log-Mel-spectrogram
plt.figure(figsize=(12, 5))
librosa.display.specshow(
    mel_spec_db,
    sr=sr,
    hop_length=hop_length,
    x_axis="time",
    y_axis="mel"
)
plt.colorbar(format="%+2.0f dB")
plt.title(f"Log-Mel Spectrogram (n_mels={n_mels}, n_fft={n_fft}, hop={hop_length})")
plt.tight_layout()
plt.show()