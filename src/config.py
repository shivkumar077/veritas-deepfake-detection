"""
Central configuration module for VERITAS.

Keeping upload limits, frame sampling defaults, and model input dimensions
here avoids scattering hardcoded values across the app, validator, and tests.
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

MAX_WIDTH: int = 1920
MAX_HEIGHT: int = 1080

ALLOWED_EXTENSIONS: tuple[str, ...] = (".mp4",)

# ---------------------------------------------------------------------------
# Frame sampling & model input settings (consistent with Phase 2 dataset prep)
# ---------------------------------------------------------------------------
MODEL_IMAGE_SIZE: tuple[int, int] = (224, 224)
DEFAULT_SAMPLE_FRAMES: int = 5
MAX_SAMPLE_FRAMES: int = 30
STREAM_CHUNK_BYTES: int = 1024 * 1024  # 1 MiB chunks when writing uploads


@dataclass(frozen=True)
class UploadLimits:
    """Immutable container for upload and sampling limits."""

    max_file_size_mb: int = MAX_FILE_SIZE_MB
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES
    max_duration_seconds: float = MAX_DURATION_SECONDS
    max_width: int = MAX_WIDTH
    max_height: int = MAX_HEIGHT
    allowed_extensions: tuple[str, ...] = ALLOWED_EXTENSIONS
    model_image_size: tuple[int, int] = MODEL_IMAGE_SIZE
    default_sample_frames: int = DEFAULT_SAMPLE_FRAMES
    max_sample_frames: int = MAX_SAMPLE_FRAMES
    stream_chunk_bytes: int = STREAM_CHUNK_BYTES


DEFAULT_UPLOAD_LIMITS = UploadLimits()


def get_upload_limits() -> UploadLimits:
    """Return the active default upload and resource-protection limits."""
    return DEFAULT_UPLOAD_LIMITS
