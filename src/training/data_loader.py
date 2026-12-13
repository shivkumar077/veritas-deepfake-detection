"""
CPU- and memory-friendly data loader for VERITAS MobileNetV2 training.

Design rules:
  - Reads the existing `data/processed/frames_metadata.csv` manifest.
  - Verifies zero video/group leakage across splits.
  - Strictly loads ONLY `train` and `val` rows (never `test`).
  - Streams images lazily from disk (small prefetch buffer) for low RAM usage.
  - Applies modest augmentation ONLY to training data; validation images are
    never augmented.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import MODEL_IMAGE_SIZE
from src.data.metadata import LABEL_TO_ID
from src.data.splits import verify_no_leakage

ALLOWED_TRAINING_SPLITS = ("train", "val")


def load_train_val_manifest(
    manifest_path: Path,
    verify_paths: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """
    Load `train` and `val` rows from `frames_metadata.csv` without touching `test`.

    Returns:
        `(train_rows, val_rows, summary)`
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frame manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    if not all_rows:
        raise ValueError(f"Frame manifest is empty: {manifest_path}")

    # Verify leakage across the ENTIRE manifest before filtering.
    leakage = verify_no_leakage(all_rows)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_count_excluded = 0

    for row in all_rows:
        split = row["split"]
        label = row["label"].strip().upper()
        if label not in LABEL_TO_ID:
            raise ValueError(f"Unknown label '{label}' in manifest row: {row}")

        parsed = {
            **row,
            "label": label,
            "label_id": LABEL_TO_ID[label],
        }

        if split == "train":
            train_rows.append(parsed)
        elif split == "val":
            val_rows.append(parsed)
        elif split == "test":
            test_count_excluded += 1
        else:
            raise ValueError(f"Unexpected split '{split}' in manifest.")

    if not train_rows or not val_rows:
        raise ValueError(
            f"Expected non-empty train and val splits, got train={len(train_rows)}, val={len(val_rows)}."
        )

    if verify_paths:
        missing = [
            r["image_path"]
            for r in (train_rows + val_rows)
            if not Path(r["image_path"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} train/val frame files listed in manifest are missing on disk "
                f"(first missing: {missing[0]})."
            )

    train_counts = Counter(r["label"] for r in train_rows)
    val_counts = Counter(r["label"] for r in val_rows)

    summary = {
        "manifest_path": str(manifest_path),
        "total_manifest_rows": len(all_rows),
        "test_rows_excluded": test_count_excluded,
        "leakage_check": leakage,
        "train": {
            "total": len(train_rows),
            "REAL": train_counts.get("REAL", 0),
            "FAKE": train_counts.get("FAKE", 0),
            "unique_videos": len({r["video_filename"] for r in train_rows}),
            "unique_groups": len({r["group_id"] for r in train_rows}),
        },
        "val": {
            "total": len(val_rows),
            "REAL": val_counts.get("REAL", 0),
            "FAKE": val_counts.get("FAKE", 0),
            "unique_videos": len({r["video_filename"] for r in val_rows}),
            "unique_groups": len({r["group_id"] for r in val_rows}),
        },
    }
    return train_rows, val_rows, summary


def build_tf_dataset(
    rows: list[dict[str, Any]],
    batch_size: int = 8,
    image_size: tuple[int, int] = MODEL_IMAGE_SIZE,
    augment: bool = False,
    shuffle: bool = False,
    seed: int = 42,
) -> Any:
    """
    Create a low-memory `tf.data.Dataset` streaming RGB images in [0, 255].

    Modest augmentation is applied ONLY when `augment=True` (training split).
    Validation datasets must always pass `augment=False, shuffle=False`.
    """
    import tensorflow as tf

    paths = [r["image_path"] for r in rows]
    labels = [float(r["label_id"]) for r in rows]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)

    target_h, target_w = image_size[1], image_size[0]

    def _load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        raw = tf.io.read_file(path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, [target_h, target_w])
        img = tf.cast(img, tf.float32)  # [0, 255]; MobileNetV2 preprocess_input runs inside model
        return img, label

    ds = ds.map(_load_image, num_parallel_calls=2)

    if augment:
        # Modest training-only augmentation preserving subtle deepfake artifacts.
        aug_layer = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal", seed=seed),
                tf.keras.layers.RandomRotation(0.04, fill_mode="nearest", seed=seed),
            ],
            name="train_augmentation",
        )

        def _augment(img: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            img = aug_layer(img, training=True)
            img = tf.image.random_brightness(img, max_delta=12.0)
            img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
            img = tf.clip_by_value(img, 0.0, 255.0)
            return img, label

        ds = ds.map(_augment, num_parallel_calls=2)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(2)  # Bounded prefetch keeps RAM usage low.
    return ds
