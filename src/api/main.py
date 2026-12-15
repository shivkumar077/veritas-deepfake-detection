"""
VERITAS FastAPI Backend Service.

Exposes the existing Python deepfake-detection pipeline over HTTP+JSON:
  - Upload precheck & safe temporary-file streaming (`src.inference.upload_validator`)
  - Automatic FFmpeg video normalization (`src.preprocessing.video_normalizer`)
  - MobileNetV2 frame inference & video aggregation (`src.inference.predictor`)
  - Mamdani fuzzy risk scoring (`src.fuzzy.risk_engine`)

Safety guarantees:
  - Model is loaded once per backend process (lifespan cache).
  - Concurrent analysis requests are guarded by a non-blocking lock so CPU/RAM
    cannot be exhausted by parallel video uploads.
  - Internal filesystem paths and raw stack traces are never returned to clients.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.config import DEFAULT_MODEL_PATH, UploadLimits, get_upload_limits
from src.inference.predictor import analyze_video_file, load_trained_model
from src.inference.upload_validator import temporary_uploaded_video, validate_video_path
from src.preprocessing.video_normalizer import (
    FFmpegUnavailableError,
    VideoNormalizationError,
    normalize_video,
)

_inference_lock = threading.Lock()

DEFAULT_DEV_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
)


def get_allowed_origins() -> list[str]:
    """Parse comma-separated CORS origins from ``VERITAS_ALLOWED_ORIGINS``.

    Falls back to local Vite development origins when unset or empty.
    Wildcard ``*`` entries are ignored so production CORS stays explicit.
    """
    raw = os.environ.get("VERITAS_ALLOWED_ORIGINS", "")
    parsed = [
        origin.strip().rstrip("/")
        for origin in raw.split(",")
        if origin.strip() and origin.strip() != "*"
    ]
    return parsed if parsed else list(DEFAULT_DEV_ORIGINS)


def ensure_model_checkpoint(model_path: Path = DEFAULT_MODEL_PATH) -> None:
    """Download the trained checkpoint at startup if missing and ``VERITAS_MODEL_URL`` is set.

    Optional ``VERITAS_MODEL_SHA256`` verifies file integrity; optional
    ``VERITAS_MODEL_AUTH_TOKEN`` is sent as a Bearer header without logging secrets.
    """
    if model_path.exists():
        return

    model_url = os.environ.get("VERITAS_MODEL_URL", "").strip()
    if not model_url:
        return

    parsed_url = urlparse(model_url)
    if parsed_url.scheme not in ("https", "http"):
        raise ValueError("VERITAS_MODEL_URL must use https:// or http://.")

    expected_sha256 = os.environ.get("VERITAS_MODEL_SHA256", "").strip().lower()
    auth_token = os.environ.get("VERITAS_MODEL_AUTH_TOKEN", "").strip()

    headers = {"User-Agent": "VERITAS-Backend/1.0"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(model_path.suffix + ".download.tmp")
    hasher = hashlib.sha256()

    try:
        req = urllib.request.Request(model_url, headers=headers)
        with urllib.request.urlopen(req, timeout=120) as response, tmp_path.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
                out.write(chunk)

        if tmp_path.stat().st_size == 0:
            raise ValueError("Downloaded model checkpoint is empty.")

        if expected_sha256 and hasher.hexdigest().lower() != expected_sha256:
            raise ValueError("Downloaded model checkpoint failed SHA-256 verification.")

        shutil.move(str(tmp_path), str(model_path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class _ModelRegistry:
    """Process-wide model cache loaded once at startup."""

    def __init__(self) -> None:
        self.model: Any | None = None
        self.model_error: str | None = None

    def load(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        if self.model is not None:
            return
        try:
            ensure_model_checkpoint(model_path)
            self.model = load_trained_model(model_path)
            self.model_error = None
        except FileNotFoundError:
            self.model = None
            self.model_error = (
                "Trained MobileNetV2 checkpoint is not available locally."
            )
        except Exception as exc:  # noqa: BLE001
            self.model = None
            self.model_error = f"Failed to load model ({type(exc).__name__})."


_registry = _ModelRegistry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _registry.load(DEFAULT_MODEL_PATH)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="VERITAS Video Forensics API",
        version="1.0.0",
        description="Hybrid MobileNetV2 + Mamdani Fuzzy Risk Assessment API for VERITAS.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        limits = get_upload_limits()
        return {
            "status": "ok",
            "model_loaded": _registry.model is not None,
            "model_name": getattr(_registry.model, "name", None) if _registry.model else None,
            "model_error": _registry.model_error,
            "limits": {
                "max_file_size_mb": limits.max_file_size_mb,
                "max_duration_seconds": limits.max_duration_seconds,
                "max_decoded_width": limits.max_decoded_width,
                "max_decoded_height": limits.max_decoded_height,
                "allowed_extensions": list(limits.allowed_extensions),
                "sample_frames": limits.default_sample_frames,
            },
        }

    @app.get("/api/config")
    def config_info() -> dict[str, Any]:
        limits = get_upload_limits()
        return {
            "max_file_size_mb": limits.max_file_size_mb,
            "max_duration_seconds": limits.max_duration_seconds,
            "max_decoded_resolution": [limits.max_decoded_width, limits.max_decoded_height],
            "normalized_max_long_edge": limits.normalized_max_long_edge,
            "allowed_formats": [ext.lstrip(".").upper() for ext in limits.allowed_extensions],
            "sample_frames": limits.default_sample_frames,
            "model_input_size": list(limits.model_image_size),
            "classification_threshold": 0.5,
            "benchmark_test_roc_auc": 0.5835,
            "experimental_notice": (
                "Experimental academic prototype (held-out DFDC test ROC-AUC 0.5835). "
                "Not production-ready; results are not definitive proof."
            ),
        }

    @app.post("/api/analyze")
    def analyze_video_endpoint(file: UploadFile = File(...)) -> dict[str, Any]:
        if _registry.model is None:
            _registry.load(DEFAULT_MODEL_PATH)
        if _registry.model is None:
            raise HTTPException(
                status_code=503,
                detail=_registry.model_error or "Trained model checkpoint is unavailable.",
            )

        if not _inference_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=429,
                detail="Another video analysis is currently in progress. Please wait a moment and retry.",
            )

        try:
            limits: UploadLimits = get_upload_limits()
            filename = Path(file.filename or "upload.mp4").name
            reported_size = getattr(file, "size", None)

            with temporary_uploaded_video(
                file.file,
                filename=filename,
                reported_size=reported_size,
                limits=limits,
            ) as (tmp_path, precheck_error):
                if precheck_error is not None:
                    raise HTTPException(status_code=400, detail=precheck_error.message)
                if tmp_path is None:
                    raise HTTPException(
                        status_code=400,
                        detail="Uploaded video could not be staged safely for inspection.",
                    )

                try:
                    norm = normalize_video(
                        input_path=tmp_path,
                        output_dir=tmp_path.parent,
                        limits=limits,
                    )
                except VideoNormalizationError as exc:
                    raise HTTPException(status_code=400, detail=exc.message) from exc
                except FFmpegUnavailableError as exc:
                    raise HTTPException(status_code=503, detail=str(exc)) from exc

                val = validate_video_path(
                    norm.normalized_path,
                    original_filename="normalized.mp4",
                    limits=limits,
                    sample_frames=limits.default_sample_frames,
                )
                if not val.is_valid:
                    raise HTTPException(status_code=400, detail=val.message)

                analysis = analyze_video_file(
                    norm.normalized_path,
                    original_filename=filename,
                    model=_registry.model,
                    limits=limits,
                    sample_frames=limits.default_sample_frames,
                    validation=val,
                )

                return {
                    "filename": filename,
                    "normalization": {
                        "original_format": norm.original_format.upper(),
                        "original_size_bytes": norm.original_size_bytes,
                        "normalized_size_bytes": norm.normalized_size_bytes,
                        "original_width": norm.effective_width,
                        "original_height": norm.effective_height,
                        "original_orientation": norm.original_orientation,
                        "normalized_width": norm.normalized_width,
                        "normalized_height": norm.normalized_height,
                        "normalized_orientation": norm.normalized_orientation,
                        "rotation_degrees": norm.rotation_degrees,
                        "duration_seconds": norm.duration_seconds,
                        "fps": norm.fps,
                        "codec_in": norm.codec_in,
                        "normalized_codec": "H.264 / yuv420p MP4",
                    },
                    "frames_analysed": analysis.sampled_frames_count,
                    "frame_results": [
                        {
                            "frame_index": fp.frame_index,
                            "source_frame_number": fp.source_frame_number,
                            "timestamp_seconds": fp.timestamp_seconds,
                            "fake_probability": fp.fake_probability,
                        }
                        for fp in analysis.frame_results
                    ],
                    "mean_fake_probability": analysis.mean_fake_probability,
                    "median_fake_probability": analysis.median_fake_probability,
                    "std_fake_probability": analysis.std_fake_probability,
                    "model_classification": analysis.model_classification,
                    "model_label_id": analysis.model_label_id,
                    "classification_threshold": analysis.classification_threshold,
                    "fuzzy": {
                        "risk_score": analysis.fuzzy_result.risk_score,
                        "risk_category": analysis.fuzzy_result.risk_category,
                        "consistency_score": analysis.fuzzy_result.consistency_score,
                        "prob_memberships": analysis.fuzzy_result.prob_memberships,
                        "consistency_memberships": analysis.fuzzy_result.consistency_memberships,
                        "active_rules": [
                            {
                                "rule_id": r.rule_id,
                                "description": r.description,
                                "antecedent_prob": r.antecedent_prob,
                                "antecedent_consistency": r.antecedent_consistency,
                                "consequent_risk": r.consequent_risk,
                                "strength": r.strength,
                            }
                            for r in analysis.fuzzy_result.active_rules
                        ],
                        "explanation": analysis.fuzzy_result.explanation,
                    },
                    "summary_explanation": analysis.summary_explanation,
                    "disclaimer": (
                        "VERITAS is an experimental academic prototype (held-out DFDC test "
                        "ROC-AUC 0.5835). Automated results are not definitive proof; real "
                        "videos may be flagged and deepfakes may be missed. The fuzzy risk "
                        "score is an experimental indicator, not a calibrated probability."
                    ),
                }
        finally:
            _inference_lock.release()

    return app


app = create_app()
