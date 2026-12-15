"""
Automated tests for VERITAS Upload Validation & Resource Protection.

Uses tiny synthetic MP4 files created with OpenCV and lightweight mocks so the
real DFDC dataset is never required.
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.config import UploadLimits, get_upload_limits
from src.inference.upload_validator import (
    ValidationResult,
    sample_frames_bounded,
    temporary_uploaded_video,
    validate_upload_precheck,
    validate_video_path,
)


def _create_synthetic_mp4(
    path: Path,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
    num_frames: int = 20,
) -> Path:
    """Create a tiny valid MP4 video using OpenCV for testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to initialize OpenCV VideoWriter for test video"
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), fill_value=(i * 10) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_file_exceeding_size_limit_rejected_before_disk_write() -> None:
    limits = get_upload_limits()
    oversized = limits.max_file_size_bytes + 1
    result = validate_upload_precheck("clip.mp4", oversized, limits=limits)
    assert result is not None
    assert not result.is_valid
    assert result.reason_code == "file_too_large"
    assert "200 MB" in result.message


def test_oversized_stream_aborts_and_cleans_temp_file() -> None:
    small_limits = UploadLimits(
        max_file_size_mb=1,
        max_file_size_bytes=1024,
        stream_chunk_bytes=256,
    )
    # Spoofed reported_size passes precheck, but actual stream exceeds 1024 bytes.
    stream = io.BytesIO(b"x" * 2048)
    with temporary_uploaded_video(
        stream, filename="spoofed.mp4", reported_size=512, limits=small_limits
    ) as (tmp_path, err):
        assert tmp_path is None
        assert err is not None
        assert err.reason_code == "file_too_large"


@pytest.mark.parametrize("bad_name", ["video.txt", "image.jpg", "archive.zip", "noext"])
def test_unsupported_extension_rejected(bad_name: str) -> None:
    result = validate_upload_precheck(bad_name, 1024)
    assert result is not None
    assert not result.is_valid
    assert result.reason_code == "unsupported_extension"


def test_empty_file_rejected(tmp_path: Path) -> None:
    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")

    result = validate_video_path(empty_mp4)
    assert not result.is_valid
    assert result.reason_code == "empty_file"
    assert str(tmp_path) not in result.message


def test_corrupted_mp4_rejected_without_exposing_path(tmp_path: Path) -> None:
    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"not-a-real-mp4-stream-just-garbage" * 100)

    result = validate_video_path(bad_mp4)
    assert not result.is_valid
    assert result.reason_code == "corrupted_or_unreadable"
    assert str(tmp_path) not in result.message
    assert "corrupt.mp4" not in result.message


def test_duration_exceeding_limit_rejected(tmp_path: Path) -> None:
    fake_file = tmp_path / "long.mp4"
    fake_file.write_bytes(b"placeholder")
    mock_info = {"frame_count": 9001, "fps": 30.0, "width": 1280, "height": 720}

    with patch("src.inference.upload_validator.validate_video_file", return_value=(True, "OK", mock_info)):
        result = validate_video_path(fake_file)

    assert not result.is_valid
    assert result.reason_code == "duration_exceeded"
    assert "5m 00s" in result.message


@pytest.mark.parametrize(
    "width,height",
    [
        (2560, 1440),
        (3840, 2160),
        (1921, 1080),
        (1280, 1081),
    ],
)
def test_resolution_exceeding_limit_rejected(tmp_path: Path, width: int, height: int) -> None:
    fake_file = tmp_path / "highres.mp4"
    fake_file.write_bytes(b"placeholder")
    mock_info = {"frame_count": 100, "fps": 30.0, "width": width, "height": height}

    with patch("src.inference.upload_validator.validate_video_file", return_value=(True, "OK", mock_info)):
        result = validate_video_path(fake_file)

    assert not result.is_valid
    assert result.reason_code == "resolution_exceeded"


def test_portrait_1080p_allowed(tmp_path: Path) -> None:
    fake_file = tmp_path / "reel.mp4"
    fake_file.write_bytes(b"placeholder")
    mock_info = {"frame_count": 150, "fps": 30.0, "width": 1080, "height": 1920}

    with patch("src.inference.upload_validator.validate_video_file", return_value=(True, "OK", mock_info)):
        result = validate_video_path(fake_file)

    assert result.is_valid
    assert result.reason_code == "ok"


@pytest.mark.parametrize(
    "bad_info",
    [
        {"frame_count": 100, "fps": 0.0, "width": 640, "height": 480},
        {"frame_count": 100, "fps": float("nan"), "width": 640, "height": 480},
        {"frame_count": 0, "fps": 30.0, "width": 640, "height": 480},
        {"frame_count": 100, "fps": 30.0, "width": 0, "height": 480},
        {"frame_count": None, "fps": 30.0, "width": 640, "height": 480},
    ],
)
def test_invalid_or_missing_metadata_rejected(tmp_path: Path, bad_info: dict) -> None:
    fake_file = tmp_path / "meta.mp4"
    fake_file.write_bytes(b"placeholder")

    with patch("src.inference.upload_validator.validate_video_file", return_value=(True, "OK", bad_info)):
        result = validate_video_path(fake_file)

    assert not result.is_valid
    assert result.reason_code == "invalid_metadata"


def test_valid_synthetic_video_accepted_and_bounded_sampling(tmp_path: Path) -> None:
    video_path = _create_synthetic_mp4(tmp_path / "valid.mp4", width=320, height=240, fps=10.0, num_frames=25)
    result = validate_video_path(video_path)

    assert result.is_valid
    assert result.reason_code == "ok"
    assert result.metadata["width"] == 320
    assert result.metadata["height"] == 240
    assert result.metadata["sample_count"] == 5
    assert len(result.metadata["sample_timestamps"]) == 5

    frames = list(sample_frames_bounded(video_path, result))
    assert len(frames) == 5
    for item in frames:
        assert item["frame_rgb"].shape == (224, 224, 3)
        assert item["timestamp_seconds"] >= 0.0


def test_temp_file_cleaned_up_on_success_and_exception(tmp_path: Path) -> None:
    video_path = _create_synthetic_mp4(tmp_path / "ok.mp4")
    raw_bytes = video_path.read_bytes()

    captured_path: Path | None = None
    with temporary_uploaded_video(
        io.BytesIO(raw_bytes), filename="ok.mp4", reported_size=len(raw_bytes)
    ) as (tmp_file, err):
        assert err is None
        assert tmp_file is not None and tmp_file.is_file()
        captured_path = tmp_file

    assert captured_path is not None and not captured_path.exists()

    captured_err_path: Path | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with temporary_uploaded_video(
            io.BytesIO(raw_bytes), filename="ok.mp4", reported_size=len(raw_bytes)
        ) as (tmp_file, err):
            assert err is None
            assert tmp_file is not None and tmp_file.is_file()
            captured_err_path = tmp_file
            raise RuntimeError("boom")

    assert captured_err_path is not None and not captured_err_path.exists()


def test_rejected_video_never_reaches_frame_extraction(tmp_path: Path) -> None:
    bad_result = ValidationResult(
        is_valid=False,
        reason_code="duration_exceeded",
        message="Video too long.",
    )
    with patch("cv2.VideoCapture") as mock_cap:
        with pytest.raises(ValueError, match="Refusing to extract frames"):
            list(sample_frames_bounded(tmp_path / "ignored.mp4", bad_result))
        mock_cap.assert_not_called()
