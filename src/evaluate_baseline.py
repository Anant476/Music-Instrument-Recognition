import os
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

DATA_DIR = "data/processed"
MODELS_DIR = "models"
REPORTS_DIR = "reports/figures"
os.makedirs(REPORTS_DIR, exist_ok=True)

# 1. Load config, normalization stats, and validation data (keeping test locked!)
with open(os.path.join(DATA_DIR, "config.json"), "r") as f:
    config = json.load(f)
class_names = [config["label_map"][str(i)] for i in range(len(config["label_map"]))]

with open(os.path.join(MODELS_DIR, "norm_stats.json"), "r") as f:
    norm = json.load(f)

X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))

# Apply the EXACT same normalization and channel dimension used in training
X_val = ((X_val - norm["mean"]) / norm["std"])[..., np.newaxis]

# 2. Load the best saved baseline model and predict on validation data
model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "baseline_cnn.keras"))
y_prob = model.predict(X_val, verbose=0)
y_pred = np.argmax(y_prob, axis=1)  # Pick the class with the highest probability

# 3. Print Precision, Recall, F1-score for every instrument
print("\n=== Baseline CNN Classification Report (Validation Set) ===")
print(classification_report(y_val, y_pred, target_names=class_names, digits=3))

# 4. Plot & save Training vs. Validation curves
with open(os.path.join(MODELS_DIR, "baseline_history.json"), "r") as f:
    history = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history["accuracy"], label="Train")
axes[0].plot(history["val_accuracy"], label="Val")
axes[0].set_title("Accuracy per Epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid()

axes[1].plot(history["loss"], label="Train")
axes[1].plot(history["val_loss"], label="Val")
axes[1].set_title("Loss per Epoch")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, "baseline_learning_curves.png"), dpi=150)
plt.close()

# 5. Plot & save Confusion Matrix
cm = confusion_matrix(y_val, y_pred)
fig, ax = plt.subplots(figsize=(9, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
plt.title("Baseline CNN Confusion Matrix (Validation Set)")
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, "baseline_confusion_matrix.png"), dpi=150)
plt.show()