import io
import os
import json
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

# --- Configuration ---
MODEL_PATH = os.path.join("models", "cnn_v3_resnet.keras")
CONFIG_PATH = os.path.join("data", "processed", "config.json")
NORM_PATH = os.path.join("models", "norm_stats.json")
SAMPLES_DIR = "samples"

SAMPLE_RATE = 44100
DURATION = 3.0
SAMPLES_PER_CLIP = int(SAMPLE_RATE * DURATION)
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 1024
EXPECTED_FRAMES = 130

FULL_NAMES = {
    "cel": "Cello",
    "cla": "Clarinet",
    "flu": "Flute",
    "gac": "Acoustic Guitar",
    "gel": "Electric Guitar",
    "org": "Organ",
    "pia": "Piano",
    "sax": "Saxophone",
    "tru": "Trumpet",
    "vio": "Violin",
    "voi": "Human Voice",
}

st.set_page_config(
    page_title="Music Instrument Recognition",
    page_icon="🎵",
    layout="wide",
)

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)
    class_codes = [config["label_map"][str(i)] for i in range(len(config["label_map"]))]
    with open(NORM_PATH, "r") as f:
        norm = json.load(f)
    return model, class_codes, norm

def extract_mel_chunks(audio_bytes, overlap=False):
    y, sr = librosa.load(audio_bytes, sr=SAMPLE_RATE, mono=True)
    if len(y) == 0:
        return None, None, None, None

    stride = SAMPLES_PER_CLIP // 2 if overlap else SAMPLES_PER_CLIP
    chunks = []
    timestamps = []

    if len(y) < SAMPLES_PER_CLIP:
        y_pad = np.pad(y, (0, SAMPLES_PER_CLIP - len(y)))
        chunks.append(y_pad)
        timestamps.append((0.0, len(y) / sr))
    else:
        for start in range(0, len(y) - SAMPLES_PER_CLIP + 1, stride):
            chunks.append(y[start : start + SAMPLES_PER_CLIP])
            timestamps.append((start / sr, (start + SAMPLES_PER_CLIP) / sr))

    specs = []
    for chunk in chunks:
        mel = librosa.feature.melspectrogram(
            y=chunk, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        if mel_db.shape[1] < EXPECTED_FRAMES:
            mel_db = np.pad(
                mel_db,
                ((0, 0), (0, EXPECTED_FRAMES - mel_db.shape[1])),
                mode="constant",
                constant_values=-80.0,
            )
        else:
            mel_db = mel_db[:, :EXPECTED_FRAMES]
        specs.append(mel_db)

    return np.array(specs, dtype=np.float32), timestamps, y, sr

# --- Sidebar: Model Info & Settings ---
with st.sidebar:
    st.header("About This Model")
    st.markdown(
        """
        **Architecture:** CNN v3 (Mini-ResNet)  
        **Features:** 128 × 130 Log-Mel Spectrograms  
        **Dataset:** IRMAS (6,705 clips, 11 classes)  
        **Split:** Leakage-free `StratifiedGroupKFold`
        """
    )

    st.divider()
    st.subheader("Inference Settings")
    use_overlap = st.toggle(
        "50% overlapping windows",
        value=True,
        help="Slides in 1.5s steps instead of 3s steps for smoother predictions on longer audio.",
    )

    st.divider()
    st.subheader("Supported Instruments (11)")
    st.caption(", ".join(f"{name} (`{code}`)" for code, name in FULL_NAMES.items()))

    st.caption(
        "**Note:** Trained on single-label clips that can contain multiple instruments; "
        "bowed strings (violin vs. cello) are the most common confusion pair."
    )

# --- Main Header ---
st.title("🎵 Music Instrument Recognition")
st.write(
    "Upload a `.wav`, `.mp3`, or `.ogg` clip (or try a built-in sample) to identify "
    "the predominant instrument, inspect confidence across time, and explore its audio spectrogram."
)

try:
    model, class_codes, norm = load_artifacts()
except Exception as e:
    st.error(f"Could not load model or config files: {e}")
    st.stop()

# --- Audio Input: Upload OR Built-in Sample ---
available_samples = []
if os.path.isdir(SAMPLES_DIR):
    available_samples = sorted(
        f for f in os.listdir(SAMPLES_DIR)
        if f.lower().endswith((".wav", ".mp3", ".ogg"))
    )

input_mode = st.radio(
    "Choose audio source",
    ["Upload an audio file", "Try a sample clip"],
    horizontal=True,
)

audio_source = None
audio_label = None

if input_mode == "Upload an audio file":
    uploaded_file = st.file_uploader(
        "Upload a `.wav`, `.mp3`, or `.ogg` file",
        type=["wav", "mp3", "ogg"],
    )
    if uploaded_file is not None:
        audio_source = uploaded_file
        audio_label = uploaded_file.name
else:
    if available_samples:
        pretty_map = {
            f: f.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
            for f in available_samples
        }
        chosen_file = st.selectbox(
            "Select a sample clip",
            available_samples,
            format_func=lambda f: pretty_map[f],
        )
        sample_path = os.path.join(SAMPLES_DIR, chosen_file)
        with open(sample_path, "rb") as f:
            audio_source = f.read()
        audio_label = pretty_map[chosen_file]
    else:
        st.warning(
            "No sample files found in `samples/`. Add a few `.wav` clips to "
            "`D:\\Music-Instrument-Recognition\\samples\\` to enable one-click demos."
        )

if audio_source is not None:
    st.caption(f"Now analyzing: **{audio_label}**")
    st.audio(audio_source)

    audio_stream = io.BytesIO(audio_source) if isinstance(audio_source, bytes) else audio_source

    with st.spinner("Extracting Log-Mel spectrograms and running inference..."):
        specs, timestamps, y, sr = extract_mel_chunks(audio_stream, overlap=use_overlap)
        if specs is None:
            st.warning("The selected audio appears to be empty.")
            st.stop()

        # Exact same standardization used during training
        specs_norm = ((specs - norm["mean"]) / norm["std"])[..., np.newaxis]
        chunk_probs = model.predict(specs_norm, verbose=0)
        avg_probs = np.mean(chunk_probs, axis=0)

    duration_sec = len(y) / sr
    top_idx = int(np.argmax(avg_probs))
    top_code = class_codes[top_idx]
    top_name = FULL_NAMES.get(top_code, top_code)
    top_conf = float(avg_probs[top_idx]) * 100

    # --- Top Summary Metrics ---
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Instrument", f"{top_name} ({top_code})")
    c2.metric("Confidence", f"{top_conf:.1f}%")
    c3.metric("Audio Analyzed", f"{duration_sec:.1f}s ({len(specs)} segment{'s' if len(specs) != 1 else ''})")

    if top_conf < 50:
        st.info(
            "Low confidence prediction — the clip may contain multiple overlapping instruments, "
            "silence, or an instrument outside the 11 trained classes."
        )

    # --- Tabs for Clean Exploration ---
    tab_pred, tab_time, tab_audio = st.tabs(
        ["Predictions", "Segment Timeline", "Waveform & Spectrogram"]
    )

    with tab_pred:
        sorted_idx = np.argsort(avg_probs)[::-1]
        labels = [f"{FULL_NAMES.get(class_codes[i], class_codes[i])} ({class_codes[i]})" for i in sorted_idx]
        values = [float(avg_probs[i]) * 100 for i in sorted_idx]

        col_chart, col_table = st.columns([1.4, 1])
        with col_chart:
            fig_bar, ax_bar = plt.subplots(figsize=(7, 4))
            colors = ["#2563eb" if i == 0 else "#94a3b8" for i in range(len(labels))]
            ax_bar.barh(labels[::-1], values[::-1], color=colors[::-1])
            ax_bar.set_xlabel("Confidence (%)")
            ax_bar.set_xlim(0, 100)
            ax_bar.set_title("Class Probabilities (All 11 Instruments)")
            plt.tight_layout()
            st.pyplot(fig_bar)
            plt.close(fig_bar)

        with col_table:
            prob_df = pd.DataFrame({
                "Instrument": [FULL_NAMES.get(class_codes[i], class_codes[i]) for i in sorted_idx],
                "Code": [class_codes[i] for i in sorted_idx],
                "Confidence (%)": [round(float(avg_probs[i]) * 100, 2) for i in sorted_idx],
            })
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

    with tab_time:
        rows = []
        for idx, (start_s, end_s) in enumerate(timestamps):
            p = chunk_probs[idx]
            best = int(np.argmax(p))
            code = class_codes[best]
            rows.append({
                "Segment": idx + 1,
                "Start (s)": round(start_s, 1),
                "End (s)": round(end_s, 1),
                "Code": code,
                "Predicted": f"{FULL_NAMES.get(code, code)} ({code})",
                "Confidence (%)": round(float(p[best]) * 100, 1),
            })
        seg_df = pd.DataFrame(rows)

        if len(seg_df) > 1:
            fig_tl, ax_tl = plt.subplots(figsize=(10, 4))
            # Subtle connecting line for overall confidence trend
            ax_tl.plot(
                seg_df["Start (s)"],
                seg_df["Confidence (%)"],
                color="#cbd5e1",
                linewidth=1.5,
                zorder=1,
            )

            # Distinct color per predicted instrument (no overlapping text labels)
            unique_codes = seg_df["Code"].unique()
            cmap = plt.get_cmap("tab10" if len(unique_codes) <= 10 else "tab20")
            for i, code in enumerate(unique_codes):
                sub = seg_df[seg_df["Code"] == code]
                ax_tl.scatter(
                    sub["Start (s)"],
                    sub["Confidence (%)"],
                    label=f"{FULL_NAMES.get(code, code)} ({code})",
                    color=cmap(i),
                    s=45,
                    zorder=2,
                )

            ax_tl.set_ylim(0, 105)
            ax_tl.set_xlim(left=0)
            ax_tl.set_xlabel("Segment Start Time (s)")
            ax_tl.set_ylabel("Top Confidence (%)")
            ax_tl.set_title("Top Prediction Confidence Across Time")
            ax_tl.grid(alpha=0.3)
            ax_tl.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.18),
                ncol=min(len(unique_codes), 4),
                frameon=False,
            )
            plt.tight_layout()
            st.pyplot(fig_tl, use_container_width=True)
            plt.close(fig_tl)
        else:
            st.caption("Upload an audio clip longer than 3 seconds to see how predictions evolve over time.")

        display_df = seg_df.drop(columns=["Code"])
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Segment Predictions (CSV)",
            data=display_df.to_csv(index=False).encode("utf-8"),
            file_name="instrument_predictions.csv",
            mime="text/csv",
        )

    with tab_audio:
        chunk_idx = 0
        if len(specs) > 1:
            chunk_idx = st.slider(
                "Select 3-second segment to inspect",
                min_value=1,
                max_value=len(specs),
                value=1,
            ) - 1

        start_s, end_s = timestamps[chunk_idx]

        # Plot 1: Separate figure for Waveform
        fig_wave, ax_wave = plt.subplots(figsize=(10, 2.8))
        librosa.display.waveshow(y, sr=sr, ax=ax_wave, color="#2563eb")
        ax_wave.axvspan(start_s, end_s, color="#f59e0b", alpha=0.35, label="Selected segment")
        ax_wave.set_title("Full Audio Waveform", pad=10)
        ax_wave.set_xlabel("Time (s)")
        ax_wave.set_ylabel("Amplitude")
        ax_wave.set_xlim(0, len(y) / sr)
        ax_wave.legend(loc="upper right", frameon=True)
        plt.tight_layout()
        st.pyplot(fig_wave, use_container_width=True)
        plt.close(fig_wave)

        # Plot 2: Separate figure for Log-Mel Spectrogram
        fig_spec, ax_spec = plt.subplots(figsize=(10, 3.6))
        img = librosa.display.specshow(
            specs[chunk_idx],
            sr=sr,
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="mel",
            ax=ax_spec,
        )
        cbar = fig_spec.colorbar(img, ax=ax_spec, format="%+2.0f dB")
        cbar.set_label("Power (dB)")
        ax_spec.set_title(
            f"Log-Mel Spectrogram (Segment {chunk_idx + 1}: {start_s:.1f}s – {end_s:.1f}s)",
            pad=10,
        )
        ax_spec.set_xlabel("Time (s)")
        ax_spec.set_ylabel("Frequency (Hz)")
        plt.tight_layout()
        st.pyplot(fig_spec, use_container_width=True)
        plt.close(fig_spec)