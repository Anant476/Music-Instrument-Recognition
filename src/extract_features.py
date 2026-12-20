import os
import json
import numpy as np
import pandas as pd
import librosa

# 1. Preprocessing configuration (single source of truth)
CONFIG = {
    "sr": 22050,
    "duration": 3.0,
    "n_fft": 2048,
    "hop_length": 512,
    "n_mels": 128,
    "target_frames": 130
}

SPLITS_CSV = "data/processed/metadata_splits.csv"
OUTPUT_DIR = "data/processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract_log_mel(filepath, config):
    """Load one audio file and return a fixed-shape log-Mel spectrogram."""
    y, sr = librosa.load(
        filepath,
        sr=config["sr"],
        mono=True,
        duration=config["duration"]
    )

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=config["n_fft"],
        hop_length=config["hop_length"],
        n_mels=config["n_mels"]
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Ensure exact width = target_frames (130)
    target = config["target_frames"]
    if mel_db.shape[1] < target:
        pad_width = target - mel_db.shape[1]
        mel_db = np.pad(
            mel_db,
            ((0, 0), (0, pad_width)),
            mode="constant",
            constant_values=mel_db.min()
        )
    else:
        mel_db = mel_db[:, :target]

    return mel_db.astype(np.float32)


def main():
    df = pd.read_csv(SPLITS_CSV)

    # Save label mapping into config.json as well
    label_map = (
        df[["label_id", "label"]]
        .drop_duplicates()
        .sort_values("label_id")
        .set_index("label_id")["label"]
        .to_dict()
    )
    CONFIG["label_map"] = {str(k): v for k, v in label_map.items()}

    with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)

    for split_name in ["train", "val", "test"]:
        split_df = df[df["split"] == split_name].reset_index(drop=True)
        print(f"\nExtracting '{split_name}' split ({len(split_df)} files)...")

        X_list = []
        y_list = split_df["label_id"].to_numpy(dtype=np.int64)

        for i, row in split_df.iterrows():
            spec = extract_log_mel(row["filepath"], CONFIG)
            X_list.append(spec)

            if (i + 1) % 500 == 0 or (i + 1) == len(split_df):
                print(f"  Processed {i + 1}/{len(split_df)}")

        X = np.stack(X_list, axis=0)  # Shape: (num_samples, 128, 130)
        np.save(os.path.join(OUTPUT_DIR, f"X_{split_name}.npy"), X)
        np.save(os.path.join(OUTPUT_DIR, f"y_{split_name}.npy"), y_list)
        print(f"  Saved X_{split_name}.npy {X.shape}, y_{split_name}.npy {y_list.shape}")


if __name__ == "__main__":
    main()