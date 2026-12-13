"""
Unit tests for Phase 0 dataset metadata, leakage-free splitting,
frame sampling, and dataset validation behavior.

NOTE: These tests use tiny temporary JSON fixtures in pytest's `tmp_path`
strictly to verify code logic. They are NOT synthetic DFDC datasets and do
NOT represent real videos or model performance.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.metadata import find_metadata_file, load_dfdc_metadata
from src.data.splits import create_video_splits, summarize_splits, verify_no_leakage
from src.data.validate_dataset import validate_dataset
from src.preprocessing.frame_extractor import compute_sample_indices


def _write_fixture_metadata(base_dir: Path, payload: dict) -> Path:
    meta_path = base_dir / "metadata.json"
    meta_path.write_text(json.dumps(payload), encoding="utf-8")
    return meta_path


def test_load_dfdc_metadata_groups_original_and_fake(tmp_path: Path) -> None:
    payload = {
        "orig_a.mp4": {"label": "REAL", "split": "train", "original": None},
        "fake_a1.mp4": {"label": "FAKE", "split": "train", "original": "orig_a.mp4"},
        "fake_a2.mp4": {"label": "FAKE", "split": "train", "original": "orig_a.mp4"},
        "bad_label.mp4": {"label": "UNKNOWN", "split": "train", "original": None},
        "notes.txt": {"label": "REAL", "split": "train", "original": None},
    }
    meta_path = _write_fixture_metadata(tmp_path, payload)
    (tmp_path / "orig_a.mp4").write_bytes(b"placeholder")

    records, warnings = load_dfdc_metadata(meta_path)
    by_name = {r.video_filename: r for r in records}

    assert set(by_name.keys()) == {"orig_a.mp4", "fake_a1.mp4", "fake_a2.mp4"}
    assert len(warnings) == 2
    assert by_name["orig_a.mp4"].label_id == 0
    assert by_name["fake_a1.mp4"].label_id == 1
    assert by_name["orig_a.mp4"].group_id == "orig_a.mp4"
    assert by_name["fake_a1.mp4"].group_id == "orig_a.mp4"
    assert by_name["fake_a2.mp4"].group_id == "orig_a.mp4"
    assert by_name["orig_a.mp4"].video_path is not None
    assert by_name["fake_a1.mp4"].video_path is None


def test_find_metadata_file_nested(tmp_path: Path) -> None:
    nested = tmp_path / "train_sample_videos"
    nested.mkdir()
    expected = _write_fixture_metadata(nested, {})
    assert find_metadata_file(tmp_path) == expected


def test_create_video_splits_prevents_group_leakage(tmp_path: Path) -> None:
    payload = {}
    for i in range(10):
        orig = f"orig_{i:02d}.mp4"
        payload[orig] = {"label": "REAL", "split": "train", "original": None}
        payload[f"fake_{i:02d}_1.mp4"] = {
            "label": "FAKE",
            "split": "train",
            "original": orig,
        }
        payload[f"fake_{i:02d}_2.mp4"] = {
            "label": "FAKE",
            "split": "train",
            "original": orig,
        }

    meta_path = _write_fixture_metadata(tmp_path, payload)
    records, warnings = load_dfdc_metadata(meta_path)
    assert warnings == []

    rows_run_1 = create_video_splits(records, 0.70, 0.15, 0.15, seed=42)
    rows_run_2 = create_video_splits(records, 0.70, 0.15, 0.15, seed=42)
    assert rows_run_1 == rows_run_2

    report = verify_no_leakage(rows_run_1)
    assert report["leaked_videos"] == 0
    assert report["leaked_groups"] == 0
    assert report["unique_groups"] == 10

    summary = summarize_splits(rows_run_1)
    assert summary["total_videos"] == 30
    assert summary["splits"]["train"]["total"] > 0
    assert summary["splits"]["val"]["total"] > 0
    assert summary["splits"]["test"]["total"] > 0


def test_verify_no_leakage_catches_violation() -> None:
    leaked_rows = [
        {"video_filename": "a.mp4", "group_id": "g1", "split": "train"},
        {"video_filename": "b.mp4", "group_id": "g1", "split": "test"},
    ]
    with pytest.raises(AssertionError, match="DATA LEAKAGE DETECTED"):
        verify_no_leakage(leaked_rows)


def test_invalid_split_ratios_raise(tmp_path: Path) -> None:
    payload = {
        "a.mp4": {"label": "REAL", "split": "train", "original": None},
        "b.mp4": {"label": "FAKE", "split": "train", "original": None},
        "c.mp4": {"label": "REAL", "split": "train", "original": None},
    }
    records, _ = load_dfdc_metadata(_write_fixture_metadata(tmp_path, payload))
    with pytest.raises(ValueError, match="sum to 1.0"):
        create_video_splits(records, 0.6, 0.2, 0.1)


def test_compute_sample_indices() -> None:
    assert compute_sample_indices(0, 5) == []
    assert compute_sample_indices(10, 0) == []
    assert compute_sample_indices(4, 10) == [0, 1, 2, 3]
    assert compute_sample_indices(100, 1) == [50]
    indices = compute_sample_indices(100, 5)
    assert indices == [0, 25, 50, 74, 99]


def test_validate_dataset_fails_gracefully_when_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = validate_dataset(tmp_path)
    captured = capsys.readouterr().out
    assert exit_code == 1
    assert "dataset_access_guide.md" in captured
