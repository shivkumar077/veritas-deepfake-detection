"""
Comprehensive tests for Phase 5 Automatic Video Normalization & Smart Upload Pipeline.

Uses local synthetic OpenCV/FFmpeg videos and targeted mocks — no internet
access or DFDC dataset required.
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from app.streamlit_app import process_uploaded_video_with_normalization
from src.config import UploadLimits
from src.inference.predictor import analyze_uploaded_video
from src.preprocessing.video_normalizer import (
    FFmpegUnavailableError,
    VideoNormalizationError,
    VideoProbeInfo,
    classify_orientation,
    compute_normalized_dimensions,
    get_ffmpeg_executable,
    normalize_video,
)


def _make_ffmpeg_synthetic_video(
    path: Path,
    width: int = 320,
    height: int = 240,
    duration_sec: float = 1.0,
    fps: int = 10,
    rotation_deg: int | None = None,
) -> Path:
    """Generate a real local video in MP4/MOV/AVI/MKV/WEBM using packaged FFmpeg."""
    exe = get_ffmpeg_executable()
    ext = path.suffix.lower()
    if ext == ".webm":
        vcodec = "libvpx"
        extra = ["-b:v", "400k"]
    else:
        vcodec = "libx264"
        extra = ["-pix_fmt", "yuv420p"]

    cmd = [
        exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={width}x{height}:rate={fps}:duration={duration_sec}",
        "-c:v",
        vcodec,
        *extra,
    ]
    if rotation_deg is not None:
        cmd.extend(["-metadata:s:v:0", f"rotate={rotation_deg}"])
    cmd.append(str(path))

    proc = subprocess.run(cmd, shell=False, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"FFmpeg testsrc failed for {path}: {proc.stderr}"
    return path


def test_dimension_calculation_preserves_aspect_and_never_upscales() -> None:
    # 4K landscape -> 1280x720
    assert compute_normalized_dimensions(3840, 2160, 1280) == (1280, 720)
    # 4K portrait -> 720x1280
    assert compute_normalized_dimensions(2160, 3840, 1280) == (720, 1280)
    # 720p -> unchanged (never upscaled)
    assert compute_normalized_dimensions(1280, 720, 1280) == (1280, 720)
    # Low-res 320x240 -> unchanged (never upscaled)
    assert compute_normalized_dimensions(320, 240, 1280) == (320, 240)
    # Square 2048x2048 -> 1280x1280
    assert compute_normalized_dimensions(2048, 2048, 1280) == (1280, 1280)
    # Orientation helper
    assert classify_orientation(1280, 720) == "landscape"
    assert classify_orientation(720, 1280) == "portrait"
    assert classify_orientation(480, 480) == "square"


@pytest.mark.parametrize(
    "width,height,expected_orient",
    [
        (640, 360, "landscape"),
        (360, 640, "portrait"),
        (360, 360, "square"),
        (1280, 720, "landscape"),
    ],
)
def test_normalize_landscape_portrait_square_720p(
    tmp_path: Path, width: int, height: int, expected_orient: str
) -> None:
    src = _make_ffmpeg_synthetic_video(tmp_path / "in.mp4", width=width, height=height)
    out_dir = tmp_path / "out"
    res = normalize_video(src, out_dir)

    assert res.normalized_path.is_file()
    assert res.original_orientation == expected_orient
    assert res.normalized_orientation == expected_orient
    assert res.normalized_width == width
    assert res.normalized_height == height

    cap = cv2.VideoCapture(str(res.normalized_path))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == width
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == height
    ok, _ = cap.read()
    cap.release()
    assert ok


def test_normalize_rotation_metadata_corrects_portrait_orientation(tmp_path: Path) -> None:
    from src.preprocessing.video_normalizer import _parse_rotation_degrees, probe_video_metadata

    # Verify parsing of both FFmpeg displaymatrix and legacy rotate metadata lines.
    assert _parse_rotation_degrees("displaymatrix: rotation of -90.00 degrees") == -90
    assert _parse_rotation_degrees("rotate          : 90") == 90

    src = _make_ffmpeg_synthetic_video(tmp_path / "base.mp4", width=320, height=180)
    fake_stderr = (
        "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'rot.mov':\n"
        "  Duration: 00:00:01.00, start: 0.000000, bitrate: 50 kb/s\n"
        "  Stream #0:0(und): Video: h264 (High), yuv420p, 320x180, 10 fps\n"
        "    Side data:\n"
        "      displaymatrix: rotation of -90.00 degrees\n"
    )
    fake_proc = subprocess.CompletedProcess(args=["ffmpeg"], returncode=1, stdout="", stderr=fake_stderr)
    with patch("subprocess.run", return_value=fake_proc):
        probe = probe_video_metadata(src)

    assert probe.rotation_degrees == -90
    assert probe.raw_width == 320 and probe.raw_height == 180
    assert probe.effective_width == 180 and probe.effective_height == 320
    assert probe.orientation == "portrait"

    with patch("src.preprocessing.video_normalizer.probe_video_metadata", return_value=probe):
        res = normalize_video(src, tmp_path / "out")

    assert res.normalized_width == 180
    assert res.normalized_height == 320
    assert res.normalized_orientation == "portrait"

    cap = cv2.VideoCapture(str(res.normalized_path))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 180
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 320
    cap.release()


@pytest.mark.parametrize("ext", [".mp4", ".mov", ".avi", ".mkv", ".webm"])
def test_supported_formats_convert_and_run_bounded_224_inference(tmp_path: Path, ext: str) -> None:
    src = _make_ffmpeg_synthetic_video(tmp_path / f"sample{ext}", width=320, height=240)
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([[0.2], [0.2], [0.2], [0.2], [0.2]])

    norm, val, analysis = analyze_uploaded_video(src, model=mock_model)

    assert norm.normalized_width == 320
    assert norm.normalized_height == 240
    assert val.is_valid
    assert analysis.sampled_frames_count == 5

    # Verify exact 224x224 RGB float32 [0, 255] input passed to MobileNetV2
    batch_arg = mock_model.predict.call_args.args[0]
    assert batch_arg.shape == (5, 224, 224, 3)
    assert batch_arg.dtype == np.float32


def test_4k_downscaled_with_mocked_probe_and_real_ffmpeg(tmp_path: Path) -> None:
    # Verify 4K dimensions compute to 1280x720 and normalize cleanly.
    src = _make_ffmpeg_synthetic_video(tmp_path / "base.mp4", width=640, height=360)
    fake_4k_probe = VideoProbeInfo(
        codec="h264",
        raw_width=3840,
        raw_height=2160,
        effective_width=3840,
        effective_height=2160,
        orientation="landscape",
        rotation_degrees=0,
        fps=30.0,
        duration_seconds=2.0,
        size_bytes=src.stat().st_size,
    )
    with patch("src.preprocessing.video_normalizer.probe_video_metadata", return_value=fake_4k_probe):
        res = normalize_video(src, tmp_path / "out")

    assert res.normalized_width == 1280
    assert res.normalized_height == 720
    assert res.normalized_orientation == "landscape"


def test_rejects_corrupt_empty_oversized_duration_and_resolution(tmp_path: Path) -> None:
    empty = tmp_path / "empty.mov"
    empty.write_bytes(b"")
    with pytest.raises(VideoNormalizationError) as exc_empty:
        normalize_video(empty, tmp_path / "o1")
    assert exc_empty.value.reason_code == "empty_file"

    corrupt = tmp_path / "corrupt.mkv"
    corrupt.write_bytes(b"garbage-not-a-video" * 50)
    with pytest.raises(VideoNormalizationError) as exc_corrupt:
        normalize_video(corrupt, tmp_path / "o2")
    assert exc_corrupt.value.reason_code == "corrupted_or_unreadable"

    src = _make_ffmpeg_synthetic_video(tmp_path / "ok.mp4", width=320, height=240)
    tiny_size_limits = UploadLimits(max_file_size_mb=0, max_file_size_bytes=10)
    with pytest.raises(VideoNormalizationError) as exc_size:
        normalize_video(src, tmp_path / "o3", limits=tiny_size_limits)
    assert exc_size.value.reason_code == "file_too_large"

    dur_probe = VideoProbeInfo("h264", 640, 360, 640, 360, "landscape", 0, 30.0, 301.0, 1000)
    with patch("src.preprocessing.video_normalizer.probe_video_metadata", return_value=dur_probe):
        with pytest.raises(VideoNormalizationError) as exc_dur:
            normalize_video(src, tmp_path / "o4")
        assert exc_dur.value.reason_code == "duration_exceeded"

    bomb_probe = VideoProbeInfo("h264", 8192, 4320, 8192, 4320, "landscape", 0, 30.0, 5.0, 1000)
    with patch("src.preprocessing.video_normalizer.probe_video_metadata", return_value=bomb_probe):
        with pytest.raises(VideoNormalizationError) as exc_res:
            normalize_video(src, tmp_path / "o5")
        assert exc_res.value.reason_code == "resolution_exceeded"


def test_conversion_timeout_and_missing_ffmpeg_handled_safely(tmp_path: Path) -> None:
    src = _make_ffmpeg_synthetic_video(tmp_path / "ok.mp4", width=320, height=240)
    ok_probe = VideoProbeInfo("h264", 320, 240, 320, 240, "landscape", 0, 10.0, 1.0, src.stat().st_size)

    with (
        patch("src.preprocessing.video_normalizer.probe_video_metadata", return_value=ok_probe),
        patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="ffmpeg", timeout=1)),
    ):
        with pytest.raises(VideoNormalizationError) as exc_to:
            normalize_video(src, tmp_path / "o_to")
        assert exc_to.value.reason_code == "normalization_timeout"

    with patch("src.preprocessing.video_normalizer.get_ffmpeg_executable", side_effect=FFmpegUnavailableError("missing")):
        with pytest.raises(FFmpegUnavailableError):
            normalize_video(src, tmp_path / "o_missing")


def test_temp_cleanup_and_no_inference_after_preprocessing_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMP", str(tmp_path))
    monkeypatch.setenv("TEMP", str(tmp_path))

    # 1) Preprocessing failure (corrupt .mov): model must NOT be called & temp dir cleaned.
    bad_upload = io.BytesIO(b"corrupt-mov-bytes" * 20)
    bad_upload.name = "bad.mov"
    bad_upload.size = len(bad_upload.getvalue())

    mock_model = MagicMock()
    stages: list[int] = []
    norm, val, analysis, err = process_uploaded_video_with_normalization(
        bad_upload,
        model=mock_model,
        stage_callback=lambda s, _: stages.append(s),
    )
    assert norm is None and analysis is None
    assert err is not None
    mock_model.predict.assert_not_called()
    assert list(tmp_path.glob("veritas_upload_*")) == []

    # 2) Successful .mov upload: all 6 stages fire & temp dir cleaned.
    good_mov = _make_ffmpeg_synthetic_video(tmp_path / "good.mov", width=320, height=240)
    raw_mov = good_mov.read_bytes()
    good_upload = io.BytesIO(raw_mov)
    good_upload.name = "good.mov"
    good_upload.size = len(raw_mov)

    mock_model.predict.return_value = np.array([[0.1], [0.1], [0.1], [0.1], [0.1]])
    stages_ok: list[int] = []
    norm2, val2, analysis2, err2 = process_uploaded_video_with_normalization(
        good_upload,
        model=mock_model,
        stage_callback=lambda s, _: stages_ok.append(s),
    )
    assert err2 is None
    assert norm2 is not None and val2 is not None and analysis2 is not None
    assert stages_ok == [1, 2, 3, 4, 5, 6]
    assert list(tmp_path.glob("veritas_upload_*")) == []
