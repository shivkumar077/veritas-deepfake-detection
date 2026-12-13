"""
Automated unit tests for Phase 3B held-out evaluation and video-level aggregation.

Runs offline using synthetic fixtures and temporary CSV manifests — never requires
the real DFDC dataset or trained model weights.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.evaluation.evaluate import (
    aggregate_video_predictions,
    compute_binary_metrics,
    load_test_manifest_only,
)
from src.training.data_loader import load_train_val_manifest


def _write_synthetic_manifest(base_dir: Path) -> Path:
    rows = []
    specs = [
        ("tr1.jpg", "vid_tr.mp4", "REAL", "train", "g1"),
        ("tr2.jpg", "vid_tr2.mp4", "FAKE", "train", "g2"),
        ("va1.jpg", "vid_va.mp4", "REAL", "val", "g3"),
        ("te1.jpg", "vid_te_real.mp4", "REAL", "test", "g4"),
        ("te2.jpg", "vid_te_real.mp4", "REAL", "test", "g4"),
        ("te3.jpg", "vid_te_fake.mp4", "FAKE", "test", "g5"),
        ("te4.jpg", "vid_te_fake.mp4", "FAKE", "test", "g5"),
    ]
    for fname, vid, label, split, gid in specs:
        img_path = base_dir / fname
        Image.new("RGB", (16, 16), color=(100, 100, 100)).save(img_path)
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
    manifest = base_dir / "frames_metadata.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def test_load_test_manifest_only_excludes_train_and_val(tmp_path: Path) -> None:
    manifest = _write_synthetic_manifest(tmp_path)
    test_rows, summary = load_test_manifest_only(manifest, verify_paths=True)

    assert len(test_rows) == 4
    assert all(r["split"] == "test" for r in test_rows)
    assert summary["train_val_rows_excluded"] == 3
    assert summary["unique_test_videos"] == 2
    assert summary["test_real_frames"] == 2
    assert summary["test_fake_frames"] == 2

    # Double-check label mapping consistency.
    for row in test_rows:
        expected_id = 1 if row["label"] == "FAKE" else 0
        assert row["label_id"] == expected_id


def test_training_loader_never_includes_test_rows(tmp_path: Path) -> None:
    manifest = _write_synthetic_manifest(tmp_path)
    train_rows, val_rows, summary = load_train_val_manifest(manifest, verify_paths=True)

    assert all(r["split"] == "train" for r in train_rows)
    assert all(r["split"] == "val" for r in val_rows)
    assert summary["test_rows_excluded"] == 4


def test_aggregate_video_predictions_one_row_per_video() -> None:
    frame_preds = [
        {"video_filename": "v_real.mp4", "group_id": "g1", "actual_label_id": 0, "predicted_probability": 0.2},
        {"video_filename": "v_real.mp4", "group_id": "g1", "actual_label_id": 0, "predicted_probability": 0.4},
        {"video_filename": "v_fake.mp4", "group_id": "g2", "actual_label_id": 1, "predicted_probability": 0.6},
        {"video_filename": "v_fake.mp4", "group_id": "g2", "actual_label_id": 1, "predicted_probability": 0.8},
        {"video_filename": "v_fake.mp4", "group_id": "g2", "actual_label_id": 1, "predicted_probability": 0.7},
    ]
    video_rows = aggregate_video_predictions(frame_preds, threshold=0.5)
    assert len(video_rows) == 2

    by_name = {r["video_filename"]: r for r in video_rows}
    real = by_name["v_real.mp4"]
    fake = by_name["v_fake.mp4"]

    assert real["frame_count"] == 2
    assert abs(real["mean_fake_probability"] - 0.3) < 1e-6
    assert abs(real["median_fake_probability"] - 0.3) < 1e-6
    assert abs(real["std_fake_probability"] - 0.1) < 1e-6
    assert real["predicted_label_id"] == 0
    assert real["predicted_label"] == "REAL"

    assert fake["frame_count"] == 3
    assert abs(fake["mean_fake_probability"] - 0.7) < 1e-6
    assert abs(fake["median_fake_probability"] - 0.7) < 1e-6
    assert fake["predicted_label_id"] == 1
    assert fake["predicted_label"] == "FAKE"


def test_aggregate_video_predictions_rejects_mixed_labels() -> None:
    bad_preds = [
        {"video_filename": "v1.mp4", "group_id": "g1", "actual_label_id": 0, "predicted_probability": 0.2},
        {"video_filename": "v1.mp4", "group_id": "g1", "actual_label_id": 1, "predicted_probability": 0.8},
    ]
    with pytest.raises(ValueError, match="Inconsistent labels"):
        aggregate_video_predictions(bad_preds)


def test_compute_binary_metrics_exact_values() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.7, 0.8, 0.9])
    m = compute_binary_metrics(y_true, y_prob, threshold=0.5, level="video")

    assert m["level"] == "video"
    assert m["positive_class"] == "FAKE"
    assert m["samples"] == 4
    assert m["accuracy"] == 0.75
    assert abs(m["precision"] - (2 / 3)) < 1e-5
    assert m["recall"] == 1.0
    assert m["confusion_matrix"]["matrix"] == [[1, 1], [0, 2]]
    assert m["roc_auc"] == 1.0
