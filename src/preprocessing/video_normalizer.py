"""
Automatic Video Normalization & Format Conversion Service for VERITAS.

Uses `imageio-ffmpeg` (self-contained FFmpeg binary, no manual user install
required) invoked strictly via `subprocess.run(..., shell=False)` with argument
arrays.

Capabilities:
  - Supports MP4, MOV, AVI, MKV, and WEBM containers (validated by actual FFmpeg
    stream probing, never trusting file extensions alone).
  - Corrects orientation from rotation metadata (90 / -90 / 180 / 270 degrees).
  - Preserves aspect ratio across landscape, portrait, and square videos.
  - Downscales >1280px long-edge inputs (including 4K) without upscaling low-res
    footage.
  - Encodes to H.264 (`libx264`) + `yuv420p` inside a temporary MP4 compatible
    with OpenCV and the existing 224x224 MobileNetV2 bounded frame sampler.
  - Enforces duration, decoded resolution (decompression bomb guard), file size,
    and subprocess timeout limits.
"""

from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import DEFAULT_UPLOAD_LIMITS, UploadLimits

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_STREAM_RE = re.compile(
    r"Stream\s+#\d+:\d+.*?:\s*Video:\s*([^,\s]+).*?,\s*(\d{2,5})x(\d{2,5})\b"
)
_FPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:fps|tbr)\b")
_ROTATE_TAG_RE = re.compile(r"rotate\s*:\s*(-?\d+)")
_DISPLAYMATRIX_RE = re.compile(r"displaymatrix:\s*rotation\s+of\s+(-?\d+(?:\.\d+)?)\s+degrees")


class FFmpegUnavailableError(RuntimeError):
    """Raised when the packaged FFmpeg binary cannot be located or executed."""


class VideoNormalizationError(RuntimeError):
    """Raised when probing or normalizing an uploaded video fails safely."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.message = message


@dataclass(frozen=True)
class VideoProbeInfo:
    """Probed metadata for an uploaded video before normalization."""

    codec: str
    raw_width: int
    raw_height: int
    effective_width: int
    effective_height: int
    orientation: str
    rotation_degrees: int
    fps: float
    duration_seconds: float
    size_bytes: int


@dataclass(frozen=True)
class NormalizationResult:
    """Output metadata from normalizing an uploaded video into a temp MP4."""

    normalized_path: Path
    original_format: str
    original_size_bytes: int
    normalized_size_bytes: int
    raw_width: int
    raw_height: int
    effective_width: int
    effective_height: int
    original_orientation: str
    normalized_width: int
    normalized_height: int
    normalized_orientation: str
    rotation_degrees: int
    fps: float
    duration_seconds: float
    codec_in: str


def get_ffmpeg_executable() -> str:
    """Return the path to the packaged FFmpeg executable or raise FFmpegUnavailableError."""
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]
    except ImportError as exc:
        raise FFmpegUnavailableError(
            "Video normalization dependency 'imageio-ffmpeg' is not installed."
        ) from exc

    try:
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        raise FFmpegUnavailableError(
            "Could not locate a working FFmpeg executable."
        ) from exc

    if not exe or not Path(exe).is_file():
        raise FFmpegUnavailableError("FFmpeg executable path does not exist on disk.")
    return exe


def classify_orientation(width: int, height: int) -> str:
    """Classify video display orientation as landscape, portrait, or square."""
    if width > height:
        return "landscape"
    if height > width:
        return "portrait"
    return "square"


def _round_even(value: int) -> int:
    """Round a positive integer to the nearest even integer >= 2 (H.264 yuv420p)."""
    return max(2, (value // 2) * 2)


def compute_normalized_dimensions(
    effective_width: int,
    effective_height: int,
    max_long_edge: int = 1280,
) -> tuple[int, int]:
    """
    Compute aspect-preserving output dimensions for H.264 `yuv420p`.

    - Never upscales low-resolution videos.
    - Downscales videos whose longer edge exceeds `max_long_edge`.
    - Guarantees even width and height >= 2.
    """
    if effective_width <= 0 or effective_height <= 0:
        raise ValueError(
            f"Dimensions must be positive, got {effective_width}x{effective_height}."
        )

    long_edge = max(effective_width, effective_height)
    if long_edge <= max_long_edge:
        return _round_even(effective_width), _round_even(effective_height)

    scale = max_long_edge / float(long_edge)
    out_w = _round_even(int(round(effective_width * scale)))
    out_h = _round_even(int(round(effective_height * scale)))
    return out_w, out_h


def _parse_rotation_degrees(stderr_text: str) -> int:
    dm_match = _DISPLAYMATRIX_RE.search(stderr_text)
    if dm_match:
        return int(round(float(dm_match.group(1))))
    tag_match = _ROTATE_TAG_RE.search(stderr_text)
    if tag_match:
        return int(tag_match.group(1))
    return 0


def _fallback_opencv_probe(video_path: Path) -> tuple[int, int, float, float]:
    """Fallback probe using OpenCV when container headers omit duration (e.g. WebM)."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return 0, 0, 0.0, 0.0
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = (frames / fps) if (fps > 0 and frames > 0) else 0.0
        return w, h, fps, dur
    finally:
        cap.release()


def probe_video_metadata(
    video_path: Path,
    limits: UploadLimits = DEFAULT_UPLOAD_LIMITS,
) -> VideoProbeInfo:
    """
    Inspect actual video stream metadata using FFmpeg (never trusting extensions).
    """
    video_path = Path(video_path)
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise VideoNormalizationError(
            "empty_file",
            "The uploaded video file is empty or missing.",
        )

    size_bytes = video_path.stat().st_size
    ffmpeg_exe = get_ffmpeg_executable()

    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(video_path)],
            shell=False,
            capture_output=True,
            text=True,
            timeout=limits.probe_timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise VideoNormalizationError(
            "probe_timeout",
            "Inspecting the uploaded video timed out. The file may be malformed.",
        ) from exc

    stderr_text = proc.stderr or ""
    stream_match = _VIDEO_STREAM_RE.search(stderr_text)
    if not stream_match:
        raise VideoNormalizationError(
            "corrupted_or_unreadable",
            "No decodable video stream was found in the uploaded file.",
        )

    codec = stream_match.group(1).lower()
    raw_w = int(stream_match.group(2))
    raw_h = int(stream_match.group(3))

    fps_match = _FPS_RE.search(stderr_text[stream_match.start() :])
    fps = float(fps_match.group(1)) if fps_match else 0.0

    dur_match = _DURATION_RE.search(stderr_text)
    if dur_match:
        hours, mins, secs = (
            float(dur_match.group(1)),
            float(dur_match.group(2)),
            float(dur_match.group(3)),
        )
        duration_sec = hours * 3600.0 + mins * 60.0 + secs
    else:
        duration_sec = 0.0

    # Some WebM/MKV headers omit Duration in header; consult OpenCV fallback.
    if duration_sec <= 0.0 or fps <= 0.0 or raw_w <= 0 or raw_h <= 0:
        cv_w, cv_h, cv_fps, cv_dur = _fallback_opencv_probe(video_path)
        raw_w = raw_w or cv_w
        raw_h = raw_h or cv_h
        fps = fps if fps > 0 else cv_fps
        duration_sec = duration_sec if duration_sec > 0 else cv_dur

    if raw_w <= 0 or raw_h <= 0 or not math.isfinite(duration_sec) or duration_sec <= 0.0:
        raise VideoNormalizationError(
            "invalid_metadata",
            "Video dimensions or duration could not be determined safely.",
        )

    rotation = _parse_rotation_degrees(stderr_text)
    if abs(rotation) % 180 == 90:
        eff_w, eff_h = raw_h, raw_w
    else:
        eff_w, eff_h = raw_w, raw_h

    return VideoProbeInfo(
        codec=codec,
        raw_width=raw_w,
        raw_height=raw_h,
        effective_width=eff_w,
        effective_height=eff_h,
        orientation=classify_orientation(eff_w, eff_h),
        rotation_degrees=rotation,
        fps=round(fps, 2) if fps > 0 else 0.0,
        duration_seconds=round(duration_sec, 2),
        size_bytes=size_bytes,
    )


def normalize_video(
    input_path: Path,
    output_dir: Path,
    limits: UploadLimits = DEFAULT_UPLOAD_LIMITS,
    output_filename: str = "normalized.mp4",
) -> NormalizationResult:
    """
    Validate and normalize a supported video into a temporary H.264/yuv420p MP4.

    Enforces:
      - File size <= `limits.max_file_size_bytes`
      - Duration <= `limits.max_duration_seconds`
      - Decoded input resolution <= `limits.max_decoded_width` x `max_decoded_height`
      - Subprocess timeout <= `limits.normalization_timeout_seconds`
      - Output size <= `limits.max_normalized_file_size_bytes`
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / output_filename

    if not input_path.is_file() or input_path.stat().st_size == 0:
        raise VideoNormalizationError(
            "empty_file",
            "The uploaded video file is empty or missing.",
        )

    if input_path.stat().st_size > limits.max_file_size_bytes:
        raise VideoNormalizationError(
            "file_too_large",
            f"Uploaded file exceeds the {limits.max_file_size_mb} MB limit.",
        )

    probe = probe_video_metadata(input_path, limits=limits)

    if probe.duration_seconds > limits.max_duration_seconds:
        mins, secs = divmod(int(round(probe.duration_seconds)), 60)
        max_m, max_s = divmod(int(round(limits.max_duration_seconds)), 60)
        raise VideoNormalizationError(
            "duration_exceeded",
            f"Video duration ({mins}m {secs:02d}s) exceeds the maximum allowed "
            f"limit of {max_m}m {max_s:02d}s.",
        )

    max_decoded_long = max(limits.max_decoded_width, limits.max_decoded_height)
    max_decoded_short = min(limits.max_decoded_width, limits.max_decoded_height)
    if (
        max(probe.effective_width, probe.effective_height) > max_decoded_long
        or min(probe.effective_width, probe.effective_height) > max_decoded_short
    ):
        raise VideoNormalizationError(
            "resolution_exceeded",
            f"Input video resolution ({probe.effective_width}×{probe.effective_height}) "
            f"exceeds the maximum supported decoded limit ({limits.max_decoded_width}×{limits.max_decoded_height}).",
        )

    out_w, out_h = compute_normalized_dimensions(
        probe.effective_width,
        probe.effective_height,
        max_long_edge=limits.normalized_max_long_edge,
    )

    ffmpeg_exe = get_ffmpeg_executable()
    # FFmpeg auto-rotates by default before applying -vf scale, correcting
    # portrait/landscape orientation metadata without stretching faces.
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        f"scale={out_w}:{out_h}:flags=lanczos",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-maxrate",
        limits.normalized_max_bitrate,
        "-bufsize",
        limits.normalized_buf_size,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            timeout=limits.normalization_timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        output_path.unlink(missing_ok=True)
        raise VideoNormalizationError(
            "normalization_timeout",
            "Video normalization timed out. Please try a shorter or smaller video.",
        ) from exc

    if proc.returncode != 0 or not output_path.is_file() or output_path.stat().st_size == 0:
        output_path.unlink(missing_ok=True)
        raise VideoNormalizationError(
            "normalization_failed",
            "Could not decode and normalize the uploaded video into a valid MP4 stream.",
        )

    norm_size = output_path.stat().st_size
    if norm_size > limits.max_normalized_file_size_bytes:
        output_path.unlink(missing_ok=True)
        raise VideoNormalizationError(
            "normalized_file_too_large",
            "Normalized video exceeded the temporary disk size limit.",
        )

    return NormalizationResult(
        normalized_path=output_path,
        original_format=input_path.suffix.lower().lstrip(".") or "unknown",
        original_size_bytes=probe.size_bytes,
        normalized_size_bytes=norm_size,
        raw_width=probe.raw_width,
        raw_height=probe.raw_height,
        effective_width=probe.effective_width,
        effective_height=probe.effective_height,
        original_orientation=probe.orientation,
        normalized_width=out_w,
        normalized_height=out_h,
        normalized_orientation=classify_orientation(out_w, out_h),
        rotation_degrees=probe.rotation_degrees,
        fps=probe.fps,
        duration_seconds=probe.duration_seconds,
        codec_in=probe.codec,
    )
