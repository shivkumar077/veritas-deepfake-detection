"""
Central configuration module for VERITAS.

Keeping upload limits, normalization bounds, frame sampling defaults, and model
input dimensions here avoids scattering hardcoded values across the app,
preprocessing, validator, and tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH: Path = PROJECT_ROOT / "models" / "mobilenetv2_best.keras"
DEFAULT_CLASSIFICATION_THRESHOLD: float = 0.5

# ---------------------------------------------------------------------------
# Upload & resource-protection limits
# ---------------------------------------------------------------------------
MAX_FILE_SIZE_MB: int = 200
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024

MAX_DURATION_SECONDS: float = 300.0  # 5 minutes

# Normalized video upper envelope (1080p); input uploads can be up to 4K
# (bounded by MAX_DECODED_WIDTH/HEIGHT) and are safely downscaled without upscaling.
MAX_WIDTH: int = 1920
MAX_HEIGHT: int = 1080

MAX_DECODED_WIDTH: int = 4096
MAX_DECODED_HEIGHT: int = 4096

ALLOWED_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")

# ---------------------------------------------------------------------------
# Automatic video normalization settings
# ---------------------------------------------------------------------------
NORMALIZED_MAX_LONG_EDGE: int = 1280
NORMALIZATION_TIMEOUT_SECONDS: int = 120
PROBE_TIMEOUT_SECONDS: int = 20
MAX_NORMALIZED_FILE_SIZE_MB: int = 200
MAX_NORMALIZED_FILE_SIZE_BYTES: int = MAX_NORMALIZED_FILE_SIZE_MB * 1024 * 1024
NORMALIZED_MAX_BITRATE: str = "4M"
NORMALIZED_BUF_SIZE: str = "8M"

# ---------------------------------------------------------------------------
# Frame sampling & model input settings (consistent with Phase 2 dataset prep)
# ---------------------------------------------------------------------------
MODEL_IMAGE_SIZE: tuple[int, int] = (224, 224)
DEFAULT_SAMPLE_FRAMES: int = 5
MAX_SAMPLE_FRAMES: int = 30
STREAM_CHUNK_BYTES: int = 1024 * 1024  # 1 MiB chunks when writing uploads


@dataclass(frozen=True)
class UploadLimits:
    """Immutable container for upload, normalization, and sampling limits."""

    max_file_size_mb: int = MAX_FILE_SIZE_MB
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES
    max_duration_seconds: float = MAX_DURATION_SECONDS
    max_width: int = MAX_WIDTH
    max_height: int = MAX_HEIGHT
    max_decoded_width: int = MAX_DECODED_WIDTH
    max_decoded_height: int = MAX_DECODED_HEIGHT
    allowed_extensions: tuple[str, ...] = ALLOWED_EXTENSIONS
    normalized_max_long_edge: int = NORMALIZED_MAX_LONG_EDGE
    normalization_timeout_seconds: int = NORMALIZATION_TIMEOUT_SECONDS
    probe_timeout_seconds: int = PROBE_TIMEOUT_SECONDS
    max_normalized_file_size_bytes: int = MAX_NORMALIZED_FILE_SIZE_BYTES
    normalized_max_bitrate: str = NORMALIZED_MAX_BITRATE
    normalized_buf_size: str = NORMALIZED_BUF_SIZE
    model_image_size: tuple[int, int] = MODEL_IMAGE_SIZE
    default_sample_frames: int = DEFAULT_SAMPLE_FRAMES
    max_sample_frames: int = MAX_SAMPLE_FRAMES
    stream_chunk_bytes: int = STREAM_CHUNK_BYTES


DEFAULT_UPLOAD_LIMITS = UploadLimits()


def get_upload_limits() -> UploadLimits:
    """Return the active default upload and resource-protection limits."""
    return DEFAULT_UPLOAD_LIMITS
