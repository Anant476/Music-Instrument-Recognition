import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report

DATA_DIR = "data/processed"
MODELS_DIR = "models"

# 1. Load data, config, and saved normalization stats
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))

with open(os.path.join(DATA_DIR, "config.json"), "r") as f:
    config = json.load(f)
class_names = [config["label_map"][str(i)] for i in range(len(config["label_map"]))]
num_classes = len(class_names)

with open(os.path.join(MODELS_DIR, "norm_stats.json"), "r") as f:
    norm = json.load(f)

X_train = ((X_train - norm["mean"]) / norm["std"])[..., np.newaxis]
X_val = ((X_val - norm["mean"]) / norm["std"])[..., np.newaxis]

# 2. Compute balanced class weights from the training labels
classes = np.unique(y_train)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weights = dict(zip(classes, weights))

print("Class weights:")
for idx, w in class_weights.items():
    print(f"  {class_names[idx]}: {w:.3f}")

# 3. Same Baseline CNN architecture
model = models.Sequential([
    layers.Input(shape=(128, 130, 1)),
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODELS_DIR, "baseline_cnn_weighted.keras"),
        monitor="val_loss",
        save_best_only=True
    )
]

# 4. Train WITH class_weight
model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks
)

# 5. Evaluate on validation set and compare Macro F1 + Cello/Flute recall
y_prob = model.predict(X_val, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print("\n=== Weighted Baseline CNN Report (Validation Set) ===")
print(classification_report(y_val, y_pred, target_names=class_names, digits=3))