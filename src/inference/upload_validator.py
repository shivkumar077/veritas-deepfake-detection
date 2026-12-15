"""
Upload validation, safe temporary-file handling, and bounded frame sampling.

Design goals:
  1. Fail fast BEFORE writing oversized or unsupported uploads to disk.
  2. Never trust filename extensions or MIME types alone — verify videos with OpenCV.
  3. Always clean up temporary files, even when validation or parsing fails.
  4. Never load an entire video into memory; yield bounded 224x224 RGB frames lazily.
  5. Keep user-facing rejection messages clear and free of local filesystem paths.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Generator, Iterator

from src.config import DEFAULT_UPLOAD_LIMITS, UploadLimits
from src.preprocessing.frame_extractor import compute_sample_indices, validate_video_file


@dataclass(frozen=True)
class ValidationResult:
    """Structured outcome of validating an uploaded video."""

    is_valid: bool
    reason_code: str
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins}m {secs:02d}s"


def _is_within_resolution_limit(width: int, height: int, limits: UploadLimits) -> bool:
    """
    Allow up to 1080p in either landscape (1920x1080) or portrait (1080x1920)
    orientation, matching real social-media videos while blocking >1080p streams.
    """
    max_long_edge = max(limits.max_width, limits.max_height)
    max_short_edge = min(limits.max_width, limits.max_height)
    return max(width, height) <= max_long_edge and min(width, height) <= max_short_edge


def clamp_sample_count(requested: int | None, limits: UploadLimits) -> int:
    """Clamp requested sampled frame count to a safe positive bound."""
    count = limits.default_sample_frames if requested is None else int(requested)
    if count <= 0:
        return 1
    return min(count, limits.max_sample_frames)


def validate_upload_precheck(
    filename: str | None,
    size_bytes: int | None,
    limits: UploadLimits = DEFAULT_UPLOAD_LIMITS,
) -> ValidationResult | None:
    """
    Validate filename extension and file size BEFORE writing any bytes to disk.

    Returns a rejecting `ValidationResult` if invalid, or `None` if precheck passes.
    """
    if not filename or not filename.strip():
        return ValidationResult(
            is_valid=False,
            reason_code="missing_file",
            message="No file was provided. Please upload an MP4 video.",
        )

    suffix = Path(filename).suffix.lower()
    if suffix not in limits.allowed_extensions:
        allowed_str = ", ".join(ext.upper().lstrip(".") for ext in limits.allowed_extensions)
        return ValidationResult(
            is_valid=False,
            reason_code="unsupported_extension",
            message=(
                f"Unsupported file format '{suffix or 'unknown'}'. "
                f"Only {allowed_str} videos are accepted."
            ),
        )

    if size_bytes is None or size_bytes <= 0:
        return ValidationResult(
            is_valid=False,
            reason_code="empty_file",
            message="The uploaded file is empty (0 bytes). Please upload a valid MP4 video.",
        )

    if size_bytes > limits.max_file_size_bytes:
        actual_mb = size_bytes / (1024 * 1024)
        return ValidationResult(
            is_valid=False,
            reason_code="file_too_large",
            message=(
                f"File size ({actual_mb:.1f} MB) exceeds the maximum allowed "
                f"limit of {limits.max_file_size_mb} MB."
            ),
            metadata={"size_bytes": size_bytes},
        )

    return None


@contextmanager
def temporary_uploaded_video(
    file_obj: BinaryIO,
    filename: str,
    reported_size: int | None = None,
    limits: UploadLimits = DEFAULT_UPLOAD_LIMITS,
) -> Iterator[tuple[Path | None, ValidationResult | None]]:
    """
    Safely stream an uploaded file into a unique temporary directory and guarantee cleanup.

    - Runs precheck (extension & reported size) before writing anything to disk.
    - Preserves the validated file suffix so FFmpeg/OpenCV can inspect the container.
    - Streams in bounded chunks and aborts immediately if actual bytes exceed the limit.
    - Always deletes the entire temporary directory (both original and any normalized
      video written inside it) when the context exits.

    Yields:
        `(temp_path, rejection)` — if `rejection` is not None, `temp_path` is None.
    """
    precheck_error = validate_upload_precheck(filename, reported_size, limits=limits)
    if precheck_error is not None:
        yield None, precheck_error
        return

    tmp_dir: Path | None = None
    tmp_path: Path | None = None
    try:
        tmp_dir = Path(tempfile.mkdtemp(prefix="veritas_upload_"))
        suffix = Path(filename).suffix.lower() or ".mp4"
        tmp_path = tmp_dir / f"original{suffix}"
        bytes_written = 0

        if hasattr(file_obj, "seek"):
            try:
                file_obj.seek(0)
            except Exception:  # noqa: BLE001
                pass

        with tmp_path.open("wb") as tmp_file:
            while True:
                chunk = file_obj.read(limits.stream_chunk_bytes)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > limits.max_file_size_bytes:
                    tmp_file.flush()
                    raise _UploadTooLargeError(bytes_written)
                tmp_file.write(chunk)

        if bytes_written == 0:
            _safe_cleanup_dir(tmp_dir)
            tmp_dir = None
            tmp_path = None
            yield (
                None,
                ValidationResult(
                    is_valid=False,
                    reason_code="empty_file",
                    message="The uploaded file is empty (0 bytes). Please upload a valid video.",
                ),
            )
            return

        yield tmp_path, None
    except _UploadTooLargeError as exc:
        _safe_cleanup_dir(tmp_dir)
        tmp_dir = None
        tmp_path = None
        actual_mb = exc.bytes_seen / (1024 * 1024)
        yield (
            None,
            ValidationResult(
                is_valid=False,
                reason_code="file_too_large",
                message=(
                    f"File size exceeded the maximum allowed limit of "
                    f"{limits.max_file_size_mb} MB (stopped at {actual_mb:.1f} MB)."
                ),
                metadata={"size_bytes": exc.bytes_seen},
            ),
        )
    finally:
        _safe_cleanup_dir(tmp_dir)


class _UploadTooLargeError(Exception):
    def __init__(self, bytes_seen: int) -> None:
        super().__init__(f"Upload exceeded limit after {bytes_seen} bytes")
        self.bytes_seen = bytes_seen


def _safe_cleanup_dir(path: Path | None) -> None:
    if path is None:
        return
    try:
        shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def validate_video_path(
    video_path: Path,
    original_filename: str | None = None,
    limits: UploadLimits = DEFAULT_UPLOAD_LIMITS,
    sample_frames: int | None = None,
) -> ValidationResult:
    """
    Validate an actual video file on disk using OpenCV and project resource limits.

    Checks:
      - Extension (when `original_filename` or path suffix is inspected)
      - File existence, non-empty size, and max size limit
      - Real OpenCV open + first-frame decode (never trusts MIME/extension alone)
      - Finite, positive FPS, width, height, and frame count
      - Duration <= `limits.max_duration_seconds`
      - Resolution within the `1920x1080` envelope (landscape or portrait)
    """
    video_path = Path(video_path)
    display_name = original_filename or video_path.name
    size_bytes = video_path.stat().st_size if video_path.is_file() else 0

    precheck = validate_upload_precheck(display_name, size_bytes, limits=limits)
    if precheck is not None:
        return precheck

    ok, reason, info = validate_video_file(video_path)
    if not ok:
        # Avoid leaking local file paths in user-facing messages.
        return ValidationResult(
            is_valid=False,
            reason_code="corrupted_or_unreadable",
            message=(
                "The uploaded file could not be read as a valid MP4 video "
                f"({reason}). Please try a different file."
            ),
            metadata={"size_bytes": size_bytes},
        )

    try:
        fps = float(info.get("fps", 0.0))
        width = int(info.get("width", 0))
        height = int(info.get("height", 0))
        frame_count = int(info.get("frame_count", 0))
    except (TypeError, ValueError):
        return ValidationResult(
            is_valid=False,
            reason_code="invalid_metadata",
            message="Video metadata is missing or invalid. Please upload a standard MP4 file.",
            metadata={"size_bytes": size_bytes},
        )

    if (
        not math.isfinite(fps)
        or fps <= 0.0
        or width <= 0
        or height <= 0
        or frame_count <= 0
    ):
        return ValidationResult(
            is_valid=False,
            reason_code="invalid_metadata",
            message=(
                "Video metadata is incomplete or invalid (zero/missing FPS, "
                "resolution, or frame count). Please upload a valid MP4 video."
            ),
            metadata={
                "size_bytes": size_bytes,
                "fps": fps,
                "width": width,
                "height": height,
                "frame_count": frame_count,
            },
        )

    duration_seconds = frame_count / fps
    if not math.isfinite(duration_seconds) or duration_seconds <= 0.0:
        return ValidationResult(
            is_valid=False,
            reason_code="invalid_metadata",
            message="Could not determine a valid video duration. Please upload a standard MP4 video.",
            metadata={"size_bytes": size_bytes},
        )

    meta = {
        "size_bytes": size_bytes,
        "duration_seconds": round(duration_seconds, 2),
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "frame_count": frame_count,
    }

    if duration_seconds > limits.max_duration_seconds:
        return ValidationResult(
            is_valid=False,
            reason_code="duration_exceeded",
            message=(
                f"Video duration ({_format_duration(duration_seconds)}) exceeds the "
                f"maximum allowed limit of {_format_duration(limits.max_duration_seconds)}."
            ),
            metadata=meta,
        )

    if not _is_within_resolution_limit(width, height, limits):
        return ValidationResult(
            is_valid=False,
            reason_code="resolution_exceeded",
            message=(
                f"Video resolution ({width}×{height}) exceeds the maximum supported "
                f"1080p limit ({limits.max_width}×{limits.max_height})."
            ),
            metadata=meta,
        )

    num_frames = clamp_sample_count(sample_frames, limits)
    sample_indices = compute_sample_indices(frame_count, num_frames)
    sample_timestamps = [round(idx / fps, 3) for idx in sample_indices]
    meta["sample_count"] = len(sample_indices)
    meta["sample_indices"] = sample_indices
    meta["sample_timestamps"] = sample_timestamps

    return ValidationResult(
        is_valid=True,
        reason_code="ok",
        message="Video passed all upload and integrity checks.",
        metadata=meta,
    )


def sample_frames_bounded(
    video_path: Path,
    validation: ValidationResult,
    num_frames: int | None = None,
    limits: UploadLimits = DEFAULT_UPLOAD_LIMITS,
) -> Generator[dict[str, Any], None, None]:
    """
    Lazily yield bounded, evenly spaced 224x224 RGB frames from a VALIDATED video.

    - Raises `ValueError` immediately if `validation.is_valid` is False so rejected
      uploads can never reach frame extraction or model inference.
    - Yields one frame dict at a time so the full video is never held in memory.
    """
    if not validation.is_valid:
        raise ValueError(
            f"Refusing to extract frames from rejected video: {validation.reason_code}"
        )

    import cv2  # Imported lazily so validation unit tests don't require cv2 upfront

    frame_count = int(validation.metadata["frame_count"])
    fps = float(validation.metadata["fps"])
    bounded_count = clamp_sample_count(num_frames, limits)
    indices = compute_sample_indices(frame_count, bounded_count)
    target_w, target_h = limits.model_image_size

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open validated video for frame sampling.")

    try:
        for seq_idx, source_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, source_idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None or frame_bgr.size == 0:
                continue

            resized_bgr = cv2.resize(
                frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA
            )
            frame_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
            yield {
                "frame_index": seq_idx,
                "source_frame_number": source_idx,
                "timestamp_seconds": round(source_idx / fps, 3) if fps > 0 else 0.0,
                "frame_rgb": frame_rgb,
            }
    finally:
        cap.release()
