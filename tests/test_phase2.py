"""
Phase 2 tests for split isolation, no-overwrite safeguards, and frame-manifest
correctness.

Tests against generated manifests in `data/processed/` verify real Phase 2
artifacts when present (without committing any dataset files).
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.data.prepare_phase2 import _check_no_overwrite
from src.data.splits import verify_no_leakage
from src.preprocessing.frame_extractor import FRAME_MANIFEST_FIELDS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VIDEO_SPLITS_CSV = PROCESSED_DIR / "video_splits.csv"
FRAMES_METADATA_CSV = PROCESSED_DIR / "frames_metadata.csv"

REQUIRED_MANIFEST_COLUMNS = {
    "image_path",
    "video_filename",
    "label",
    "split",
    "frame_index",
    "timestamp_seconds",
    "group_id",
}


def test_frame_manifest_fields_include_required_columns() -> None:
    missing = REQUIRED_MANIFEST_COLUMNS - set(FRAME_MANIFEST_FIELDS)
    assert missing == set(), f"Missing required manifest fields: {missing}"


def test_check_no_overwrite_blocks_existing_manifest(tmp_path: Path) -> None:
    existing = tmp_path / "video_splits.csv"
    existing.write_text("header\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to silently overwrite"):
        _check_no_overwrite([existing], force=False)

    # Explicit force=True permits overwrite.
    _check_no_overwrite([existing], force=True)


def test_video_splits_manifest_has_no_leakage() -> None:
    if not VIDEO_SPLITS_CSV.is_file():
        pytest.skip("data/processed/video_splits.csv not generated yet.")

    with VIDEO_SPLITS_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) > 0
    report = verify_no_leakage(rows)
    assert report["leaked_videos"] == 0
    assert report["leaked_groups"] == 0


def test_frames_manifest_structure_isolation_and_rgb_size() -> None:
    if not FRAMES_METADATA_CSV.is_file():
        pytest.skip("data/processed/frames_metadata.csv not generated yet.")

    from PIL import Image

    with FRAMES_METADATA_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) > 0
    assert REQUIRED_MANIFEST_COLUMNS.issubset(set(rows[0].keys()))

    # Verify zero video or group leakage across all extracted frames.
    leakage = verify_no_leakage(rows)
    assert leakage["leaked_videos"] == 0
    assert leakage["leaked_groups"] == 0

    # Verify timestamps are non-negative and image paths are unique.
    seen_paths: set[str] = set()
    for row in rows:
        path = row["image_path"]
        assert path not in seen_paths, f"Duplicate image_path in manifest: {path}"
        seen_paths.add(path)
        assert float(row["timestamp_seconds"]) >= 0.0
        assert row["label"] in {"REAL", "FAKE"}
        assert row["split"] in {"train", "val", "test"}

    # Verify every frame exists and sample a few images for RGB 224x224 mode/size.
    for row in rows:
        assert Path(row["image_path"]).is_file(), f"Missing frame file: {row['image_path']}"

    for row in rows[:: max(1, len(rows) // 10)]:
        with Image.open(row["image_path"]) as img:
            assert img.size == (224, 224), f"Expected 224x224, got {img.size}"
            assert img.mode == "RGB", f"Expected RGB mode, got {img.mode}"
