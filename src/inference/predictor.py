"""
Video-level inference service for VERITAS.

Connects:
  1. Upload & video validation (`src.inference.upload_validator`)
  2. Bounded frame sampling (`sample_frames_bounded`, 224x224 RGB)
  3. Saved MobileNetV2 classifier (`models/mobilenetv2_best.keras`, loaded once)
  4. Video-level probability aggregation (mean, median, std, 0.5 threshold)
  5. Explainable Mamdani fuzzy risk scoring (`src.fuzzy.risk_engine`)

Label mapping:
  REAL = 0
  FAKE = 1 (positive class; sigmoid output = P(FAKE))
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    DEFAULT_CLASSIFICATION_THRESHOLD,
    DEFAULT_MODEL_PATH,
    DEFAULT_UPLOAD_LIMITS,
    UploadLimits,
)
from src.data.metadata import ID_TO_LABEL
from src.fuzzy.risk_engine import FuzzyRiskResult, evaluate_fuzzy_risk
from src.inference.upload_validator import (
    ValidationResult,
    sample_frames_bounded,
    validate_video_path,
)
from src.preprocessing.video_normalizer import (
    NormalizationResult,
    normalize_video,
)


@dataclass(frozen=True)
class FramePrediction:
    """Prediction details for one sampled video frame."""

    frame_index: int
    source_frame_number: int
    timestamp_seconds: float
    fake_probability: float


@dataclass(frozen=True)
class VideoAnalysisResult:
    """Complete video-level deepfake & fuzzy risk assessment."""

    validation: ValidationResult
    sampled_frames_count: int
    frame_results: list[FramePrediction]
    mean_fake_probability: float
    median_fake_probability: float
    std_fake_probability: float
    model_classification: str
    model_label_id: int
    classification_threshold: float
    fuzzy_result: FuzzyRiskResult
    summary_explanation: str


def load_trained_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
    """
    Load the trained Keras `.keras` model from disk.

    Raises FileNotFoundError clearly if the checkpoint is missing — never
    silently substitutes random weights or another model.
    """
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model checkpoint not found at expected location: {model_path.name}. "
            "Train the model first (python -m src.training.train) before running inference."
        )

    from tensorflow import keras

    return keras.models.load_model(str(model_path))


def analyze_video_file(
    video_path: Path,
    original_filename: str | None = None,
    model: Any | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    limits: UploadLimits = DEFAULT_UPLOAD_LIMITS,
    sample_frames: int | None = None,
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
    validation: ValidationResult | None = None,
) -> VideoAnalysisResult:
    """
    Run the full bounded inference + fuzzy risk assessment pipeline on a video.

    - Validates the video first (if `validation` is not already supplied).
    - Refuses to run if validation fails.
    - Loads the model once (or reuses a pre-loaded `model`).
    - Samples bounded 224x224 RGB frames lazily without loading the whole video.
    - Passes raw [0, 255] float32 frames into the model (which embeds
      `mobilenet_v2.preprocess_input`, matching training identically).
    """
    video_path = Path(video_path)
    val_result = validation or validate_video_path(
        video_path,
        original_filename=original_filename,
        limits=limits,
        sample_frames=sample_frames,
    )
    if not val_result.is_valid:
        raise ValueError(f"Video failed validation ({val_result.reason_code}): {val_result.message}")

    loaded_model = model if model is not None else load_trained_model(model_path)

    sampled_items = list(
        sample_frames_bounded(
            video_path,
            validation=val_result,
            num_frames=sample_frames,
            limits=limits,
        )
    )
    if not sampled_items:
        raise RuntimeError("No readable frames could be extracted from the validated video.")

    # Batch is tiny (e.g., 5 frames of 224x224x3 float32 ≈ 3 MB) -> single forward pass.
    batch = np.stack([item["frame_rgb"] for item in sampled_items], axis=0).astype(np.float32)
    probs = np.asarray(loaded_model.predict(batch, verbose=0), dtype=np.float64).ravel()

    if probs.size != len(sampled_items):
        raise RuntimeError(
            f"Model returned {probs.size} predictions for {len(sampled_items)} sampled frames."
        )

    probs = np.clip(probs, 0.0, 1.0)
    frame_results = [
        FramePrediction(
            frame_index=int(item["frame_index"]),
            source_frame_number=int(item["source_frame_number"]),
            timestamp_seconds=float(item["timestamp_seconds"]),
            fake_probability=round(float(p), 6),
        )
        for item, p in zip(sampled_items, probs)
    ]

    mean_prob = float(np.mean(probs))
    median_prob = float(np.median(probs))
    std_prob = float(np.std(probs)) if probs.size > 1 else 0.0
    label_id = 1 if mean_prob >= threshold else 0
    classification = ID_TO_LABEL[label_id]

    fuzzy_result = evaluate_fuzzy_risk(probs)

    summary = (
        f"Model classified this clip as {classification} "
        f"(mean FAKE probability {mean_prob * 100:.1f}%, threshold {threshold:.2f}) "
        f"across {len(frame_results)} sampled frame(s), with an experimental fuzzy risk "
        f"assessment of {fuzzy_result.risk_category} ({fuzzy_result.risk_score:.1f}/100)."
    )

    return VideoAnalysisResult(
        validation=val_result,
        sampled_frames_count=len(frame_results),
        frame_results=frame_results,
        mean_fake_probability=round(mean_prob, 6),
        median_fake_probability=round(median_prob, 6),
        std_fake_probability=round(std_prob, 6),
        model_classification=classification,
        model_label_id=label_id,
        classification_threshold=threshold,
        fuzzy_result=fuzzy_result,
        summary_explanation=summary,
    )


def analyze_uploaded_video(
    input_path: Path,
    original_filename: str | None = None,
    work_dir: Path | None = None,
    model: Any | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    limits: UploadLimits = DEFAULT_UPLOAD_LIMITS,
    sample_frames: int | None = None,
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
) -> tuple[NormalizationResult, ValidationResult, VideoAnalysisResult]:
    """
    Full smart-upload pipeline for any supported video format (MP4/MOV/AVI/MKV/WEBM):
      1. Validate & normalize input into a temporary H.264/yuv420p MP4.
      2. Validate the normalized MP4 with OpenCV.
      3. Run bounded 224x224 RGB frame extraction, MobileNetV2 inference,
         video-level aggregation, and fuzzy risk assessment.

    If `work_dir` is None, creates and cleans up its own temporary directory for
    the normalized MP4.
    """
    import shutil
    import tempfile

    input_path = Path(input_path)
    owns_dir = work_dir is None
    target_dir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="veritas_norm_"))

    try:
        norm_result = normalize_video(
            input_path=input_path,
            output_dir=target_dir,
            limits=limits,
        )
        val_result = validate_video_path(
            norm_result.normalized_path,
            original_filename="normalized.mp4",
            limits=limits,
            sample_frames=sample_frames,
        )
        if not val_result.is_valid:
            raise ValueError(
                f"Normalized video failed OpenCV validation ({val_result.reason_code}): "
                f"{val_result.message}"
            )
        analysis = analyze_video_file(
            norm_result.normalized_path,
            original_filename=original_filename or input_path.name,
            model=model,
            model_path=model_path,
            limits=limits,
            sample_frames=sample_frames,
            threshold=threshold,
            validation=val_result,
        )
        return norm_result, val_result, analysis
    finally:
        if owns_dir:
            shutil.rmtree(target_dir, ignore_errors=True)
