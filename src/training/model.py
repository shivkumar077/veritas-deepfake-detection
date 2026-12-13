"""
MobileNetV2 transfer learning architecture for VERITAS.

Label mapping (consistent across training, validation, evaluation, and inference):
    REAL = 0
    FAKE = 1   (positive class; sigmoid output represents P(FAKE))

The model embeds `mobilenet_v2.preprocess_input` inside the computation graph
so saved `.keras` checkpoints accept raw RGB float32 images in [0, 255] and can
be loaded directly via `keras.models.load_model()` without rebuilding manually.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from src.config import MODEL_IMAGE_SIZE
from src.data.metadata import LABEL_TO_ID

INPUT_SHAPE: tuple[int, int, int] = (MODEL_IMAGE_SIZE[0], MODEL_IMAGE_SIZE[1], 3)
POSITIVE_CLASS_NAME: str = "FAKE"
POSITIVE_CLASS_ID: int = LABEL_TO_ID[POSITIVE_CLASS_NAME]
DEFAULT_DROPOUT_RATE: float = 0.3
DEFAULT_LEARNING_RATE: float = 1e-4


def compute_balanced_class_weights(labels: list[int] | np.ndarray) -> dict[int, float]:
    """
    Compute balanced class weights from TRAINING labels only.

    Formula (scikit-learn 'balanced'):
        weight[c] = n_samples / (n_classes * n_samples_in_class[c])
    """
    arr = np.asarray(labels, dtype=np.int32)
    if arr.size == 0:
        raise ValueError("Cannot compute class weights from empty labels.")

    classes = np.unique(arr)
    if len(classes) < 2:
        raise ValueError(
            f"Expected both REAL (0) and FAKE (1) classes in training labels, found: {classes.tolist()}"
        )

    weights = compute_class_weight(class_weight="balanced", classes=classes, y=arr)
    return {int(cls): round(float(w), 6) for cls, w in zip(classes, weights)}


def build_mobilenetv2_classifier(
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    dropout_rate: float = DEFAULT_DROPOUT_RATE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weights: str | None = "imagenet",
    freeze_base: bool = True,
) -> Any:
    """
    Build and compile the VERITAS MobileNetV2 binary classifier.

    Args:
        input_shape: RGB image shape, default `(224, 224, 3)`.
        dropout_rate: Dropout probability before the sigmoid output layer.
        learning_rate: Initial Adam learning rate.
        weights: `'imagenet'` for real training (fails loudly if download fails;
                 never silently falls back to random weights). `None` is only
                 intended for fast offline unit tests.
        freeze_base: Whether to keep MobileNetV2 convolutional layers frozen.
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=input_shape, name="rgb_input")
    # MobileNetV2 expects RGB pixel values scaled from [0, 255] -> [-1, 1].
    preprocessed = keras.applications.mobilenet_v2.preprocess_input(inputs)

    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base_model.trainable = not freeze_base

    # Pass training=False so BatchNorm layers inside the frozen base keep their
    # ImageNet running statistics during head training.
    x = base_model(preprocessed, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="fake_probability")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="veritas_mobilenetv2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5),
            keras.metrics.Precision(name="precision", thresholds=0.5),
            keras.metrics.Recall(name="recall", thresholds=0.5),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model
