"""
Automated tests for the video-level inference service (`src/inference/predictor.py`)
and Streamlit upload-to-inference pipeline (`app/streamlit_app.py`).

Uses tiny synthetic MP4 files and lightweight mock models — never requires the
real DFDC dataset.
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from app.streamlit_app import process_uploaded_video
from src.inference.predictor import analyze_video_file, load_trained_model
from src.inference.upload_validator import ValidationResult


def _make_synthetic_mp4(path: Path, frames: int = 15, fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((240, 320, 3), fill_value=(i * 15) % 255, dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()
    return path


def test_load_trained_model_missing_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.keras"
    with pytest.raises(FileNotFoundError, match="Trained model checkpoint not found"):
        load_trained_model(missing)


def test_analyze_video_file_aggregates_and_runs_fuzzy(tmp_path: Path) -> None:
    video_path = _make_synthetic_mp4(tmp_path / "sample.mp4")

    mock_model = MagicMock()
    # 5 sampled frames -> FAKE probabilities averaging 0.80 -> FAKE & HIGH fuzzy risk
    mock_model.predict.return_value = np.array([[0.78], [0.80], [0.82], [0.79], [0.81]])

    result = analyze_video_file(video_path, model=mock_model)

    # Verify model received 5 frames of 224x224x3 float32 in [0, 255]
    mock_model.predict.assert_called_once()
    batch_arg = mock_model.predict.call_args.args[0]
    assert batch_arg.shape == (5, 224, 224, 3)
    assert batch_arg.dtype == np.float32

    assert result.sampled_frames_count == 5
    assert abs(result.mean_fake_probability - 0.80) < 1e-5
    assert abs(result.median_fake_probability - 0.80) < 1e-5
    assert result.model_classification == "FAKE"
    assert result.model_label_id == 1
    assert result.fuzzy_result.risk_category == "HIGH"
    assert 65.0 <= result.fuzzy_result.risk_score <= 100.0


def test_analyze_video_file_real_classification_below_threshold(tmp_path: Path) -> None:
    video_path = _make_synthetic_mp4(tmp_path / "real_like.mp4")

    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([[0.10], [0.15], [0.12], [0.11], [0.12]])

    result = analyze_video_file(video_path, model=mock_model)
    assert result.model_classification == "REAL"
    assert result.model_label_id == 0
    assert result.fuzzy_result.risk_category == "LOW"


def test_analyze_video_file_refuses_rejected_validation(tmp_path: Path) -> None:
    mock_model = MagicMock()
    rejected = ValidationResult(
        is_valid=False,
        reason_code="duration_exceeded",
        message="Video too long.",
    )
    with pytest.raises(ValueError, match="Video failed validation"):
        analyze_video_file(tmp_path / "bad.mp4", model=mock_model, validation=rejected)
    mock_model.predict.assert_not_called()


def test_streamlit_process_uploaded_video_success(tmp_path: Path) -> None:
    mp4_bytes = _make_synthetic_mp4(tmp_path / "up.mp4").read_bytes()
    upload = io.BytesIO(mp4_bytes)
    upload.name = "up.mp4"
    upload.size = len(mp4_bytes)

    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([[0.50], [0.50], [0.50], [0.50], [0.50]])

    val_res, analysis, err = process_uploaded_video(upload, model=mock_model)
    assert err is None
    assert val_res is not None and val_res.is_valid
    assert analysis is not None
    assert analysis.model_classification == "FAKE"  # >= 0.50
    assert analysis.fuzzy_result.risk_category == "MODERATE"


def test_streamlit_process_uploaded_video_rejects_invalid_extension() -> None:
    upload = io.BytesIO(b"not-a-video")
    upload.name = "notes.txt"
    upload.size = 11

    mock_model = MagicMock()
    val_res, analysis, err = process_uploaded_video(upload, model=mock_model)
    assert analysis is None
    assert err is not None and "Unsupported file format" in err
    assert val_res is not None and not val_res.is_valid
    mock_model.predict.assert_not_called()


def test_streamlit_process_uploaded_video_missing_model_no_fake_result(tmp_path: Path) -> None:
    mp4_bytes = _make_synthetic_mp4(tmp_path / "up.mp4").read_bytes()
    upload = io.BytesIO(mp4_bytes)
    upload.name = "up.mp4"
    upload.size = len(mp4_bytes)

    val_res, analysis, err = process_uploaded_video(
        upload, model=None, model_path=tmp_path / "missing.keras"
    )
    assert val_res is not None and val_res.is_valid
    assert analysis is None
    assert err is not None and "unavailable" in err.lower()


def test_streamlit_process_uploaded_video_cleans_temp_file_on_inference_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mp4_bytes = _make_synthetic_mp4(tmp_path / "err.mp4").read_bytes()
    upload = io.BytesIO(mp4_bytes)
    upload.name = "err.mp4"
    upload.size = len(mp4_bytes)

    # Track temp files created during this test.
    before = set(Path(tmp_path).glob("veritas_upload_*"))
    monkeypatch.setenv("TMP", str(tmp_path))
    monkeypatch.setenv("TEMP", str(tmp_path))

    bad_model = MagicMock()
    bad_model.predict.side_effect = RuntimeError("Simulated inference crash")

    val_res, analysis, err = process_uploaded_video(upload, model=bad_model)
    after = set(Path(tmp_path).glob("veritas_upload_*"))

    assert val_res is not None and val_res.is_valid
    assert analysis is None
    assert err is not None and "RuntimeError" in err
    assert after == before  # Temp file must be deleted even after inference crash
