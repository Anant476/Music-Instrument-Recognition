import os
from collections import Counter
import soundfile as sf

DATA_DIR = "data/IRMAS/IRMAS-TrainingData"

sample_rates = Counter()
durations = Counter()
channels = Counter()
recording_groups = set()
files_per_group = Counter()
errors = []

total_files = 0

for label in sorted(os.listdir(DATA_DIR)):
    label_path = os.path.join(DATA_DIR, label)
    if not os.path.isdir(label_path):
        continue

    for filename in os.listdir(label_path):
        if not filename.lower().endswith(".wav"):
            continue

        total_files += 1
        filepath = os.path.join(label_path, filename)

        # Strip the trailing __1.wav, __2.wav, etc. to estimate the base recording ID
        # Example: "008__[cel][nod][cla]0058__1.wav" -> "008__[cel][nod][cla]0058"
        base_id = filename.rsplit("__", 1)[0]
        recording_groups.add((label, base_id))
        files_per_group[(label, base_id)] += 1

        try:
            # sf.info() reads metadata FAST without loading the full audio array
            info = sf.info(filepath)
            sample_rates[info.samplerate] += 1
            channels[info.channels] += 1
            durations[round(info.duration, 2)] += 1
        except Exception as e:
            errors.append((filepath, str(e)))

print(f"Total WAV files: {total_files}")
print(f"Unique (label, base_recording) groups: {len(recording_groups)}")
print(f"Groups with multiple clips (>1): {sum(1 for c in files_per_group.values() if c > 1)}")
print(f"Sample rates: {dict(sample_rates)}")
print(f"Channels: {dict(channels)}")
print(f"Rounded durations (seconds): {dict(durations)}")
print(f"Unreadable files: {len(errors)}")
if errors:
    print("First 5 errors:", errors[:5])