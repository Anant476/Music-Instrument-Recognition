import os
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

DATA_DIR = "data/processed"
MODELS_DIR = "models"

# 1. Load data & config
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))

with open(os.path.join(DATA_DIR, "config.json"), "r") as f:
    config = json.load(f)
class_names = [config["label_map"][str(i)] for i in range(len(config["label_map"]))]

def prepare_for_efficientnet(X):
    X_clipped = np.clip(X, -80.0, 0.0)
    X_scaled = (X_clipped + 80.0) / 80.0 * 255.0
    return np.repeat(X_scaled[..., np.newaxis], 3, axis=-1).astype(np.float32)

X_train = prepare_for_efficientnet(X_train)
X_val = prepare_for_efficientnet(X_val)

# 2. Load the Stage 1 model we just trained
model = tf.keras.models.load_model(
    os.path.join(MODELS_DIR, "efficientnet_b1_stage1.keras")
)

# 3. Unfreeze ONLY the top 30 layers of EfficientNetB1 (keep BatchNorm frozen)
base_model = model.layers[0]
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers[-30:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

# 4. Recompile with a smaller learning rate (1e-4)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 5. Train Stage 2
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODELS_DIR, "efficientnet_b1_finetuned.keras"),
        monitor="val_loss",
        save_best_only=True
    )
]

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=32,
    callbacks=callbacks
)

# 6. Evaluate on validation set
y_prob = model.predict(X_val, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print("\n=== EfficientNetB1 Stage 2 (Fine-Tuned) Report (Validation Set) ===")
print(classification_report(y_val, y_pred, target_names=class_names, digits=3))