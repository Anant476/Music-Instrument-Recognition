from pathlib import Path
from collections import Counter

# 1. Locate our dataset
dataset_path = Path("data/IRMAS/IRMAS-TrainingData")

# 2. Check whether the folder exists
if not dataset_path.exists():
    print("Dataset folder not found!")
    print("Check the folder location.")
else:
    print("Dataset folder found!")

    # 3. Find all WAV audio files
    audio_files = list(dataset_path.rglob("*.wav"))

    print("\nTotal audio files:", len(audio_files))

    # 4. Count files in each instrument folder
    instrument_counts = Counter(
        file.parent.name for file in audio_files
    )

    print("\nInstrument distribution:")

    for instrument, count in sorted(instrument_counts.items()):
        print(instrument, ":", count)

    # 5. Display a few filenames
    print("\nFirst 5 audio files:")

    for file in audio_files[:5]:
        print(file.name)
