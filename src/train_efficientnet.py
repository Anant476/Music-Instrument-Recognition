import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report

DATA_DIR = "data/processed"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# 1. Load precomputed Log-Mel Spectrograms
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))

with open(os.path.join(DATA_DIR, "config.json"), "r") as f:
    config = json.load(f)
class_names = [config["label_map"][str(i)] for i in range(len(config["label_map"]))]
num_classes = len(class_names)

# 2. Convert dB [-80, 0] -> [0, 255] and repeat 1 channel -> 3 RGB-like channels
def prepare_for_efficientnet(X):
    X_clipped = np.clip(X, -80.0, 0.0)
    X_scaled = (X_clipped + 80.0) / 80.0 * 255.0
    X_rgb = np.repeat(X_scaled[..., np.newaxis], 3, axis=-1)
    return X_rgb.astype(np.float32)

X_train = prepare_for_efficientnet(X_train)
X_val = prepare_for_efficientnet(X_val)
print("EfficientNet input shapes -> Train:", X_train.shape, "Val:", X_val.shape)

# 3. Load pretrained EfficientNetB1 (without ImageNet's 1000-class top layer)
base_model = tf.keras.applications.EfficientNetB1(
    include_top=False,
    weights="imagenet",
    input_shape=(128, 130, 3)
)
base_model.trainable = False  # Stage 1: freeze pretrained weights

# 4. Attach our custom 11-class instrument head
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 5. Train Stage 1 (feature extraction only — head weights update)
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODELS_DIR, "efficientnet_b1_stage1.keras"),
        monitor="val_loss",
        save_best_only=True
    )
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=32,
    callbacks=callbacks
)

# 6. Evaluate on validation set
y_prob = model.predict(X_val, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print("\n=== EfficientNetB1 Stage 1 (Frozen) Report (Validation Set) ===")
print(classification_report(y_val, y_pred, target_names=class_names, digits=3))