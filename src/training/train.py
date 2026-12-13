"""
VERITAS Phase 3A — MobileNetV2 Transfer Learning Training Script (CPU-friendly).

Trains the frozen-base MobileNetV2 binary classifier using ONLY the `train` and
`val` partitions from `data/processed/frames_metadata.csv`. Test frames are NOT
loaded or evaluated in this phase.

Saves:
  - models/mobilenetv2_best.keras        (best val_loss checkpoint; git-ignored)
  - reports/training_history.json        (epoch-by-epoch metrics)
  - reports/training_config.json         (hyperparameters, seed, class weights)
  - reports/validation_metrics.json      (validation metrics at threshold 0.5)
  - reports/figures/training_loss.png    (git-ignored)
  - reports/figures/training_accuracy.png (git-ignored)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_IMAGE_SIZE
from src.data.metadata import ID_TO_LABEL, LABEL_TO_ID
from src.training.data_loader import build_tf_dataset, load_train_val_manifest
from src.training.model import (
    DEFAULT_DROPOUT_RATE,
    DEFAULT_LEARNING_RATE,
    POSITIVE_CLASS_ID,
    POSITIVE_CLASS_NAME,
    build_mobilenetv2_classifier,
    compute_balanced_class_weights,
)

DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "frames_metadata.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_best.keras"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def set_global_seed(seed: int) -> None:
    """Fix Python, NumPy, and TensorFlow seeds for reproducible training."""
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def compute_validation_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification metrics with FAKE (1) as the positive class."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true_int = np.asarray(y_true, dtype=np.int32)
    y_prob_flt = np.asarray(y_prob, dtype=np.float64).ravel()
    y_pred = (y_prob_flt >= threshold).astype(np.int32)

    cm = confusion_matrix(y_true_int, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    roc_auc: float | None = None
    if len(np.unique(y_true_int)) == 2:
        roc_auc = round(float(roc_auc_score(y_true_int, y_prob_flt)), 6)

    return {
        "split": "val",
        "positive_class": POSITIVE_CLASS_NAME,
        "positive_class_id": POSITIVE_CLASS_ID,
        "threshold": threshold,
        "samples": int(len(y_true_int)),
        "accuracy": round(float(accuracy_score(y_true_int, y_pred)), 6),
        "precision": round(float(precision_score(y_true_int, y_pred, pos_label=1, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true_int, y_pred, pos_label=1, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_true_int, y_pred, pos_label=1, zero_division=0)), 6),
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "labels": ["REAL (0)", "FAKE (1)"],
            "tn_real_correct": tn,
            "fp_real_as_fake": fp,
            "fn_fake_as_real": fn,
            "tp_fake_correct": tp,
        },
        "note": (
            "Validation metrics are used for checkpoint selection and monitoring only. "
            "They do NOT represent final held-out test performance."
        ),
    }


def save_training_plots(history_dict: dict[str, list[float]], figures_dir: Path) -> list[str]:
    """Save training/validation loss and accuracy PNG plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history_dict["loss"]) + 1))
    saved: list[str] = []

    loss_path = figures_dir / "training_loss.png"
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history_dict["loss"], marker="o", label="Train Loss")
    plt.plot(epochs, history_dict["val_loss"], marker="o", label="Validation Loss")
    plt.title("VERITAS MobileNetV2 — Loss Curve (Frozen Base)")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.xticks(epochs)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_path, dpi=150)
    plt.close()
    saved.append(str(loss_path))

    acc_path = figures_dir / "training_accuracy.png"
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history_dict["accuracy"], marker="o", label="Train Accuracy")
    plt.plot(epochs, history_dict["val_accuracy"], marker="o", label="Validation Accuracy")
    plt.title("VERITAS MobileNetV2 — Accuracy Curve (Frozen Base)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.05)
    plt.xticks(epochs)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(acc_path, dpi=150)
    plt.close()
    saved.append(str(acc_path))

    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VERITAS MobileNetV2 classifier (frozen base).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT_RATE)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    start_time = time.time()

    import tensorflow as tf
    from tensorflow import keras

    set_global_seed(args.seed)
    devices = [d.name for d in tf.config.list_physical_devices()]
    print(f"[INFO] TensorFlow {tf.__version__} | Devices: {devices}", flush=True)

    print("[STEP 1] Loading and verifying train/val manifest (test split excluded)...", flush=True)
    train_rows, val_rows, manifest_summary = load_train_val_manifest(args.manifest, verify_paths=True)
    print(f"  Train: {manifest_summary['train']}", flush=True)
    print(f"  Val:   {manifest_summary['val']}", flush=True)
    print(f"  Test rows excluded: {manifest_summary['test_rows_excluded']}", flush=True)

    train_labels = [int(r["label_id"]) for r in train_rows]
    class_weights = compute_balanced_class_weights(train_labels)
    print(f"[STEP 2] Computed balanced class weights (train only): {class_weights}", flush=True)

    train_ds = build_tf_dataset(
        train_rows,
        batch_size=args.batch_size,
        image_size=MODEL_IMAGE_SIZE,
        augment=True,
        shuffle=True,
        seed=args.seed,
    )
    val_ds = build_tf_dataset(
        val_rows,
        batch_size=args.batch_size,
        image_size=MODEL_IMAGE_SIZE,
        augment=False,
        shuffle=False,
        seed=args.seed,
    )

    print("[STEP 3] Building MobileNetV2 with ImageNet pretrained weights (frozen base)...", flush=True)
    # Explicit weights="imagenet" — raises if download fails (never falls back to random weights).
    model = build_mobilenetv2_classifier(
        input_shape=(MODEL_IMAGE_SIZE[0], MODEL_IMAGE_SIZE[1], 3),
        dropout_rate=args.dropout,
        learning_rate=args.learning_rate,
        weights="imagenet",
        freeze_base=True,
    )
    total_params = int(model.count_params())
    trainable_params = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    non_trainable_params = total_params - trainable_params
    print(
        f"  Params: total={total_params:,} | trainable={trainable_params:,} | "
        f"frozen={non_trainable_params:,}",
        flush=True,
    )

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(args.model_out),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print(
        f"[STEP 4] Training frozen-base model (max {args.epochs} epochs, "
        f"batch_size={args.batch_size}, lr={args.learning_rate})...",
        flush=True,
    )
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    history_dict: dict[str, list[float]] = {
        k: [round(float(v), 6) for v in vals] for k, vals in history.history.items()
    }
    best_epoch_idx = int(np.argmin(history_dict["val_loss"]))
    best_epoch = best_epoch_idx + 1

    print(f"[STEP 5] Reloading best checkpoint from {args.model_out} for validation evaluation...", flush=True)
    best_model = keras.models.load_model(str(args.model_out))
    val_probs = best_model.predict(val_ds, verbose=0).ravel()
    val_true = np.asarray([int(r["label_id"]) for r in val_rows], dtype=np.int32)
    val_metrics = compute_validation_metrics(val_true, val_probs, threshold=0.5)
    val_metrics["best_epoch"] = best_epoch
    val_metrics["best_val_loss"] = history_dict["val_loss"][best_epoch_idx]

    elapsed_sec = round(time.time() - start_time, 2)
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = save_training_plots(history_dict, args.figures_dir)

    config_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tensorflow_version": tf.__version__,
        "devices": devices,
        "seed": args.seed,
        "architecture": {
            "backbone": "MobileNetV2",
            "weights": "imagenet",
            "base_frozen": True,
            "input_shape": [MODEL_IMAGE_SIZE[0], MODEL_IMAGE_SIZE[1], 3],
            "preprocessing": "mobilenet_v2.preprocess_input ([0, 255] -> [-1, 1])",
            "head": ["GlobalAveragePooling2D", f"Dropout({args.dropout})", "Dense(1, sigmoid)"],
            "total_params": total_params,
            "trainable_params": trainable_params,
            "non_trainable_params": non_trainable_params,
        },
        "label_mapping": LABEL_TO_ID,
        "id_to_label": {str(k): v for k, v in ID_TO_LABEL.items()},
        "positive_class": POSITIVE_CLASS_NAME,
        "classification_threshold": 0.5,
        "class_weights_train_only": {str(k): v for k, v in class_weights.items()},
        "hyperparameters": {
            "batch_size": args.batch_size,
            "max_epochs": args.epochs,
            "epochs_ran": len(history_dict["loss"]),
            "best_epoch": best_epoch,
            "optimizer": "Adam",
            "initial_learning_rate": args.learning_rate,
            "loss": "BinaryCrossentropy",
            "early_stopping": {"monitor": "val_loss", "patience": 3, "restore_best_weights": True},
            "reduce_lr_on_plateau": {"monitor": "val_loss", "factor": 0.5, "patience": 2, "min_lr": 1e-6},
        },
        "augmentation_train_only": [
            "RandomFlip('horizontal')",
            "RandomRotation(0.04)",
            "random_brightness(max_delta=12.0)",
            "random_contrast(0.9, 1.1)",
        ],
        "dataset_summary": manifest_summary,
        "training_time_seconds": elapsed_sec,
        "model_artifact": str(args.model_out),
        "plots_saved": plot_paths,
    }

    (args.reports_dir / "training_config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )
    (args.reports_dir / "training_history.json").write_text(
        json.dumps(history_dict, indent=2), encoding="utf-8"
    )
    (args.reports_dir / "validation_metrics.json").write_text(
        json.dumps(val_metrics, indent=2), encoding="utf-8"
    )

    print("\n=== TRAINING COMPLETE ===")
    print(f"Elapsed time: {elapsed_sec:.1f}s | Best epoch: {best_epoch}/{len(history_dict['loss'])}")
    print("Best validation metrics (FAKE = positive, threshold = 0.5):")
    print(json.dumps(val_metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
