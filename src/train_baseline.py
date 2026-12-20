import os
import json
import numpy as np
import tensorflow as tf

DATA_DIR = "data/processed"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# 1. Load the precomputed Log-Mel Spectrograms and labels
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))

# 2. Load config.json to read number of classes automatically
with open(os.path.join(DATA_DIR, "config.json"), "r") as f:
    config = json.load(f)
num_classes = len(config["label_map"])

# 3. Standardize using ONLY training set statistics (prevents data leakage!)
train_mean = float(X_train.mean())
train_std = float(X_train.std())

X_train = (X_train - train_mean) / train_std
X_val = (X_val - train_mean) / train_std

# Save mean & std into models/ so the Streamlit app uses the exact same scaling later
with open(os.path.join(MODELS_DIR, "norm_stats.json"), "w") as f:
    json.dump({"mean": train_mean, "std": train_std}, f, indent=2)

# 4. Add a channel dimension at the end: (N, 128, 130) -> (N, 128, 130, 1)
X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]

print("Train shape:", X_train.shape, "Val shape:", X_val.shape)
print(f"Norm stats -> mean: {train_mean:.2f}, std: {train_std:.2f}")
print("Num classes:", num_classes)



from tensorflow.keras import layers, models

# 5. Build a simple baseline 2D CNN
model = models.Sequential([
    layers.Input(shape=(128, 130, 1)),

    # Block 1: spots simple patterns (edges, horizontal notes, vertical plucks)
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    # Block 2: combines simple patterns into richer harmonic shapes
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    # Block 3: captures higher-level instrument textures
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    # Classifier Head
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation="softmax")
])

# 6. Print the layer-by-layer summary
model.summary()






# 7. Compile the model (tell Keras HOW to learn)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 8. Set up callbacks to stop early if val_loss stops improving and save the best model
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODELS_DIR, "baseline_cnn.keras"),
        monitor="val_loss",
        save_best_only=True
    )
]

# 9. Train the model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32,
    callbacks=callbacks
)

# 10. Save training history so we can plot accuracy/loss curves later
with open(os.path.join(MODELS_DIR, "baseline_history.json"), "w") as f:
    json.dump(history.history, f, indent=2)

# 11. Print final best validation metrics
best_val_loss, best_val_acc = model.evaluate(X_val, y_val, verbose=0)
print(f"\nBest Validation Loss: {best_val_loss:.4f}")
print(f"Best Validation Accuracy: {best_val_acc * 100:.2f}%")
print("Saved best model to models/baseline_cnn.keras")