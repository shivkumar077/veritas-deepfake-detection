"""
Automated unit tests for Phase 3A MobileNetV2 training utilities.

Runs completely offline without requiring the DFDC dataset or downloading
ImageNet weights (`weights=None` is used strictly for unit-testing the
architecture, output shape, and .keras save/load roundtrip).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data.metadata import LABEL_TO_ID
from src.training.data_loader import build_tf_dataset, load_train_val_manifest
from src.training.model import (
    INPUT_SHAPE,
    POSITIVE_CLASS_ID,
    POSITIVE_CLASS_NAME,
    build_mobilenetv2_classifier,
    compute_balanced_class_weights,
)


def test_label_mapping_consistent() -> None:
    assert LABEL_TO_ID == {"REAL": 0, "FAKE": 1}
    assert POSITIVE_CLASS_NAME == "FAKE"
    assert POSITIVE_CLASS_ID == 1
    assert INPUT_SHAPE == (224, 224, 3)


def test_compute_balanced_class_weights_matches_expected_formula() -> None:
    # Mimic our exact DFDC train counts: 270 REAL (0), 1190 FAKE (1)
    labels = [0] * 270 + [1] * 1190
    weights = compute_balanced_class_weights(labels)
    total = 270 + 1190
    expected_0 = total / (2 * 270)
    expected_1 = total / (2 * 1190)
    assert set(weights.keys()) == {0, 1}
    assert abs(weights[0] - expected_0) < 1e-4
    assert abs(weights[1] - expected_1) < 1e-4
    # Minority class REAL (0) must receive a higher weight than FAKE (1).
    assert weights[0] > weights[1]


def test_compute_balanced_class_weights_rejects_single_class() -> None:
    with pytest.raises(ValueError, match="Expected both REAL"):
        compute_balanced_class_weights([1, 1, 1])


def test_load_train_val_manifest_excludes_test_split(tmp_path: Path) -> None:
    # Create tiny dummy RGB images inside tmp_path.
    rows = []
    specs = [
        ("t1.jpg", "v1.mp4", "REAL", "train", "g1"),
        ("t2.jpg", "v2.mp4", "FAKE", "train", "g2"),
        ("va1.jpg", "v3.mp4", "REAL", "val", "g3"),
        ("va2.jpg", "v4.mp4", "FAKE", "val", "g4"),
        ("te1.jpg", "v5.mp4", "REAL", "test", "g5"),
    ]
    for fname, vid, label, split, gid in specs:
        img_path = tmp_path / fname
        Image.new("RGB", (224, 224), color=(120, 130, 140)).save(img_path)
        rows.append(
            {
                "image_path": str(img_path),
                "video_filename": vid,
                "label": label,
                "split": split,
                "frame_index": 0,
                "timestamp_seconds": 0.0,
                "group_id": gid,
            }
        )

    manifest = tmp_path / "frames_metadata.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    train_rows, val_rows, summary = load_train_val_manifest(manifest, verify_paths=True)
    assert len(train_rows) == 2
    assert len(val_rows) == 2
    assert summary["test_rows_excluded"] == 1
    assert all(r["split"] == "train" for r in train_rows)
    assert all(r["split"] == "val" for r in val_rows)


def test_validation_dataset_is_not_augmented_and_has_224_rgb_shape(tmp_path: Path) -> None:
    img_path = tmp_path / "val_img.jpg"
    arr = np.full((224, 224, 3), 100, dtype=np.uint8)
    arr[:, :112, :] = 200  # Asymmetric left/right so horizontal flip would change it
    Image.fromarray(arr, mode="RGB").save(img_path)

    rows = [{"image_path": str(img_path), "label_id": 0}]
    ds = build_tf_dataset(rows, batch_size=1, image_size=(224, 224), augment=False, shuffle=False)

    pass_1, label_1 = next(iter(ds))
    pass_2, label_2 = next(iter(ds))

    assert tuple(pass_1.shape) == (1, 224, 224, 3)
    assert float(label_1.numpy()[0]) == 0.0
    assert float(label_2.numpy()[0]) == 0.0
    # Two consecutive reads with augment=False must be bit-for-bit identical.
    np.testing.assert_array_equal(pass_1.numpy(), pass_2.numpy())
    # Left half must remain brighter than right half (no horizontal flip).
    assert float(pass_1.numpy()[0, :, :50, :].mean()) > float(pass_1.numpy()[0, :, -50:, :].mean())


def test_model_output_shape_frozen_base_and_save_load(tmp_path: Path) -> None:
    from tensorflow import keras

    # weights=None strictly for fast offline unit testing (no network call).
    model = build_mobilenetv2_classifier(weights=None, freeze_base=True)
    x = np.random.randint(0, 256, size=(2, 224, 224, 3), dtype=np.uint8).astype(np.float32)
    y = model.predict(x, verbose=0)

    assert y.shape == (2, 1)
    assert np.all((y >= 0.0) & (y <= 1.0))

    # Confirm base model is frozen (only Dense head weights are trainable).
    trainable_count = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    assert trainable_count == 1280 * 1 + 1  # GlobalAvgPool (1280) -> Dense(1)

    model_path = tmp_path / "test_mobilenetv2.keras"
    model.save(str(model_path))
    reloaded = keras.models.load_model(str(model_path))
    y_reloaded = reloaded.predict(x, verbose=0)
    np.testing.assert_allclose(y, y_reloaded, atol=1e-5)
