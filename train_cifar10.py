"""Train a Keras Sequential CNN on CIFAR-10, plot training curves, and export the model."""

import json
import os

# Use PyTorch backend for Keras 3 (Python 3.13 compatible)
os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import matplotlib
import numpy as np
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUM_CLASSES = 10
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def load_and_prepare_data(val_size: float = 0.1, seed: int = 42):
    """Load CIFAR-10, normalize pixel values to [0, 1], and split into train/val/test."""
    (x_train_full, y_train_full), (x_test, y_test) = keras.datasets.cifar10.load_data()

    x_train_full = x_train_full.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train, x_val, y_train_raw, y_val_raw = train_test_split(
        x_train_full,
        y_train_full,
        test_size=val_size,
        random_state=seed,
        stratify=y_train_full,
    )

    y_train = keras.utils.to_categorical(y_train_raw, NUM_CLASSES)
    y_val = keras.utils.to_categorical(y_val_raw, NUM_CLASSES)
    y_test_cat = keras.utils.to_categorical(y_test, NUM_CLASSES)

    return (x_train, y_train), (x_val, y_val), (x_test, y_test_cat)


def build_cnn_model(input_shape=(32, 32, 3), num_classes: int = NUM_CLASSES) -> keras.Sequential:
    """Build a Sequential CNN with Conv2D, BatchNormalization, MaxPooling2D, and Dropout."""
    model = keras.Sequential(
        [
            keras.layers.Input(shape=input_shape),
            # Block 1
            keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.MaxPooling2D(pool_size=(2, 2)),
            keras.layers.Dropout(0.2),
            # Block 2
            keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.MaxPooling2D(pool_size=(2, 2)),
            keras.layers.Dropout(0.3),
            # Block 3
            keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.MaxPooling2D(pool_size=(2, 2)),
            keras.layers.Dropout(0.4),
            # Classifier head
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="cifar10_cnn",
    )
    return model


def plot_training_curves(history: keras.callbacks.History, output_path: str = "training_curves.png"):
    """Plot training and validation accuracy/loss curves and save to disk."""
    hist = history.history
    epochs = range(1, len(hist["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, hist["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    axes[0].plot(epochs, hist["val_accuracy"], label="Val Accuracy", marker="s", markersize=3)
    axes[0].axhline(0.70, color="green", linestyle="--", linewidth=1, label="70% Target")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, hist["loss"], label="Train Loss", marker="o", markersize=3)
    axes[1].plot(epochs, hist["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    keras.utils.set_random_seed(42)

    print("Step 1: Loading and preparing CIFAR-10 dataset...")
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_and_prepare_data()
    print(f"  Train: {x_train.shape}, Val: {x_val.shape}, Test: {x_test.shape}")

    print("Step 2: Building Sequential CNN model...")
    model = build_cnn_model()
    model.summary()

    print("Step 3: Compiling model with categorical_crossentropy and Adam...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("Step 4: Training for up to 20 epochs with EarlyStopping...")
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        x_train,
        y_train,
        batch_size=128,
        epochs=20,
        validation_data=(x_val, y_val),
        callbacks=[early_stopping],
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, batch_size=128, verbose=0)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4%}")

    print("Step 5: Saving model and plotting training curves...")
    model_path = "cifar10_cnn.keras"
    model.save(model_path)

    curves_path = "training_curves.png"
    plot_training_curves(history, curves_path)

    metrics_summary = {
        "epochs_trained": len(history.history["accuracy"]),
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "model_path": model_path,
        "curves_path": curves_path,
        "class_names": CLASS_NAMES,
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"Saved model to {model_path}, curves to {curves_path}, metrics to metrics.json")


if __name__ == "__main__":
    main()
