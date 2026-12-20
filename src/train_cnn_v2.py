import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report

DATA_DIR = "data/processed"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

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

# 2. SpecAugment function (applied ONLY to training data)
def spec_augment(x, y):
    # Random frequency mask (hide up to 16 Mel bands)
    freq_mask_param = 16
    f = tf.random.uniform([], 0, freq_mask_param, dtype=tf.int32)
    f0 = tf.random.uniform([], 0, 128 - f, dtype=tf.int32)
    freq_mask = tf.concat([
        tf.ones([f0, 130, 1]),
        tf.zeros([f, 130, 1]),
        tf.ones([128 - f0 - f, 130, 1])
    ], axis=0)
    x = x * freq_mask

    # Random time mask (hide up to 20 time frames)
    time_mask_param = 20
    t = tf.random.uniform([], 0, time_mask_param, dtype=tf.int32)
    t0 = tf.random.uniform([], 0, 130 - t, dtype=tf.int32)
    time_mask = tf.concat([
        tf.ones([128, t0, 1]),
        tf.zeros([128, t, 1]),
        tf.ones([128, 130 - t0 - t, 1])
    ], axis=1)
    x = x * time_mask

    return x, y

# Build tf.data pipeline so augmentation happens on the fly each epoch
BATCH_SIZE = 32
train_ds = (
    tf.data.Dataset.from_tensor_slices((X_train, y_train))
    .shuffle(len(X_train))
    .map(spec_augment, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
val_ds = (
    tf.data.Dataset.from_tensor_slices((X_val, y_val))
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# 3. Stronger Custom CNN with BatchNormalization
def conv_block(filters, dropout_rate=0.2):
    return [
        layers.Conv2D(filters, (3, 3), padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(filters, (3, 3), padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(dropout_rate),
    ]

model = models.Sequential(
    [layers.Input(shape=(128, 130, 1))]
    + conv_block(32, dropout_rate=0.15)
    + conv_block(64, dropout_rate=0.2)
    + conv_block(128, dropout_rate=0.25)
    + [
        layers.Conv2D(256, (3, 3), padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ]
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 4. Callbacks: save best, reduce LR on plateau, early stop
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODELS_DIR, "cnn_v2_specaug.keras"),
        monitor="val_loss",
        save_best_only=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )
]

# 5. Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=40,
    callbacks=callbacks
)

with open(os.path.join(MODELS_DIR, "cnn_v2_history.json"), "w") as f:
    json.dump(history.history, f, indent=2)

# 6. Evaluate on validation set
y_prob = model.predict(val_ds, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print("\n=== CNN v2 + BatchNorm + SpecAugment Report (Validation Set) ===")
print(classification_report(y_val, y_pred, target_names=class_names, digits=3))