# 🎵 Music Instrument Recognition

[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://music-instrument-recognition.streamlit.app)

An end-to-end deep learning system that classifies the predominant musical instrument across **11 IRMAS classes** from raw audio using **Log-Mel spectrograms** and a custom **Mini-ResNet CNN**, served via an interactive **Streamlit** web app.

## Key Highlights
* **Leakage-Free Validation:** Uses `StratifiedGroupKFold` so 3-second chunks from the same recording never leak across train, validation, and test splits.
* **Disciplined Iteration:** Progressed through 6 controlled experiments—benchmarking a custom CNN, class weighting, frozen/fine-tuned `EfficientNetB1` transfer learning, SpecAugment + BatchNorm, and finally a custom **Mini-ResNet with Label Smoothing**.
* **Interactive Streamlit Demo:** Supports custom file uploads (`.wav`, `.mp3`, `.ogg`) and built-in sample clips, 50% overlapping sliding windows, color-coded segment timelines, full 11-class probabilities, waveform + Log-Mel spectrogram inspection, and CSV export.

## Model Comparison (Leakage-Free Validation Set)

| Experiment | Model | Trainable Params | Val Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: | :---: |
| Exp 1 | Baseline 2D CNN | 94,091 | 60.8% | 0.599 |
| Exp 2 | Baseline CNN + Class Weights | 94,091 | 59.0% | 0.586 |
| Exp 3 | EfficientNetB1 (Frozen) | 14,091 | 52.2% | 0.493 |
| Exp 4 | EfficientNetB1 (Fine-tuned top 30) | 2,469,771 | 58.9% | 0.576 |
| Exp 5 | CNN v2 + BatchNorm + SpecAugment | 585,131 | 76.2% | 0.741 |
| **Exp 6** | **CNN v3 (Mini-ResNet + Label Smoothing + SpecAugment)** | — | **80.2%** | **0.788** |

### Final Locked Test Set Result (CNN v3 Mini-ResNet)
* **Test Accuracy:** `79.1%`
* **Macro F1:** `0.775`
* **Weighted F1:** `0.788`
* **Strongest Classes:** Human Voice (`0.963` F1), Clarinet (`0.868` F1), Piano (`0.865` F1), Organ (`0.859` F1), Acoustic Guitar (`0.800` F1).
* **Primary Error Mode:** Bowed string overlap—19 violin clips were misclassified as cello due to similar harmonic envelopes.

![Learning Curves](reports/figures/cnn_v3_learning_curves.png)
![Test Confusion Matrix](reports/figures/cnn_v3_test_confusion_matrix.png)

## Supported Instruments (11)
`cel` (Cello) · `cla` (Clarinet) · `flu` (Flute) · `gac` (Acoustic Guitar) · `gel` (Electric Guitar) · `org` (Organ) · `pia` (Piano) · `sax` (Saxophone) · `tru` (Trumpet) · `vio` (Violin) · `voi` (Human Voice)

## Project Structure
```text
Music-Instrument-Recognition/
├── app.py                        # Streamlit web application
├── data/
│   └── processed/
│       └── config.json           # Label map & preprocessing config
├── models/
│   ├── cnn_v3_resnet.keras       # Final champion model
│   ├── cnn_v3_history.json       # Training history
│   └── norm_stats.json           # Train-set mean/std normalization
├── notebooks/
│   └── 02_train_cnn_v2_colab.ipynb
├── reports/
│   └── figures/                  # Confusion matrix & learning curves
├── samples/                      # Short demo audio clips for one-click testing
├── src/
│   ├── evaluate_baseline.py
│   ├── train_baseline_weighted.py
│   ├── train_efficientnet.py
│   ├── finetune_efficientnet.py
│   ├── train_cnn_v2.py
│   └── evaluate_final.py
├── requirements.txt
└── README.md
```

## Run Locally
```bash
git clone [https://github.com/](https://github.com/)Anant476/Music-Instrument-Recognition.git
cd Music-Instrument-Recognition

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser, upload any `.wav`, `.mp3`, or `.ogg` file (or switch to **Try a sample clip**).

## Dataset
Trained on the **IRMAS (Instrument Recognition in Musical Audio Signals)** dataset (6,705 polyphonic 3-second excerpts sampled at 44.1 kHz). Because IRMAS clips can contain overlapping instruments while assigning a single predominant label, training uses **Label Smoothing (`0.1`)**, **SpecAugment**, and mild **Gaussian noise** to prevent overconfidence.
