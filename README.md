# CIFAR-10 Image Classification with Keras CNN

A Convolutional Neural Network (CNN) built with Keras (`Sequential` API) to classify images from the CIFAR-10 dataset, achieving **82.92% test accuracy** (exceeding the 70% target) and exporting the trained model for deployment.

## Implementation Steps

1. **Load, Normalize, and Split Dataset**: Loads CIFAR-10 (`50,000` training and `10,000` test images of shape `32x32x3`), normalizes pixel values to `[0, 1]`, splits the training set into `45,000` training and `5,000` validation images (stratified), and one-hot encodes the 10 class labels.
2. **Sequential CNN Architecture**:
   - **Block 1**: 2× `Conv2D(32, 3x3, padding="same", activation="relu")` + `BatchNormalization` + `MaxPooling2D(2x2)` + `Dropout(0.2)`
   - **Block 2**: 2× `Conv2D(64, 3x3, padding="same", activation="relu")` + `BatchNormalization` + `MaxPooling2D(2x2)` + `Dropout(0.3)`
   - **Block 3**: `Conv2D(128, 3x3, padding="same", activation="relu")` + `BatchNormalization` + `MaxPooling2D(2x2)` + `Dropout(0.4)`
   - **Classifier Head**: `Flatten` → `Dense(128, activation="relu")` + `BatchNormalization` + `Dropout(0.5)` → `Dense(10, activation="softmax")`
3. **Compile**: Uses `categorical_crossentropy` loss and the `Adam` optimizer (`learning_rate=1e-3`).
4. **Train with Early Stopping**: Trains for up to `20` epochs (`batch_size=128`) with `EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)`.
5. **Export & Visualize**: Saves the trained model to `cifar10_cnn.keras`, plots training/validation accuracy and loss curves to `training_curves.png`, and writes evaluation metrics to `metrics.json`.

## Project Structure

| File | Description |
| --- | --- |
| `train_cifar10.py` | End-to-end data preparation, model definition, training, evaluation, plotting, and export script |
| `cifar10_cnn.keras` | Exported Keras model (`.keras` format) |
| `training_curves.png` | Training and validation accuracy/loss plots across epochs |
| `metrics.json` | Recorded training, validation, and test metrics |
| `README.md` | Project documentation |

## Results

| Metric | Value |
| --- | --- |
| Epochs Trained | 20 (best weights restored from epoch 18) |
| Final Train Accuracy | 83.63% |
| Best Validation Accuracy | 83.88% |
| Test Accuracy | **82.92%** |
| Test Loss | 0.5074 |

![Training Curves](training_curves.png)

## Setup & Usage

### Prerequisites

- Python 3.10+
- `keras`, `torch` (or `tensorflow`), `numpy`, `matplotlib`, `scikit-learn`

### Train the Model

```bash
python train_cifar10.py
```

### Load the Exported Model for Inference

```python
import os
os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import numpy as np

model = keras.models.load_model("cifar10_cnn.keras")
# Example: predict on normalized 32x32x3 RGB image batch
sample = np.zeros((1, 32, 32, 3), dtype="float32")
predictions = model.predict(sample)
predicted_class = int(np.argmax(predictions, axis=1)[0])
```
