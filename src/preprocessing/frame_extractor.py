"""
Video validation and frame extraction utilities using OpenCV.

Each video is validated before extraction so unreadable or corrupted files are
skipped gracefully and logged instead of crashing the pipeline.

Extracted frames are:
  - Sampled evenly across the video (configurable count).
  - Resized to 224x224 pixels (MobileNetV2 default input size).
  - Saved under `<output_dir>/<split>/<label>/<video_stem>_frame_XX.jpg`.
  - Recorded in a metadata list that links every frame back to its source video.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

DEFAULT_IMAGE_SIZE: tuple[int, int] = (224, 224)
DEFAULT_FRAMES_PER_VIDEO: int = 10


def _import_cv2() -> Any:
    """Import OpenCV lazily with a helpful message if it is not installed yet."""
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "OpenCV (opencv-python) is required for video validation and frame "
            "extraction. Install project dependencies with:\n"
            "    pip install -r requirements.txt"
        ) from exc
    return cv2


def compute_sample_indices(total_frames: int, num_frames: int) -> list[int]:
    """
    Choose up to `num_frames` evenly spaced frame indices from `[0, total_frames - 1]`.

    This helper uses pure Python so it can be unit-tested without OpenCV.
    """
    if total_frames <= 0 or num_frames <= 0:
        return []

    if total_frames <= num_frames:
        return list(range(total_frames))

    if num_frames == 1:
        return [total_frames // 2]

    step = (total_frames - 1) / (num_frames - 1)
    indices = [round(i * step) for i in range(num_frames)]
    # Remove any accidental duplicates while preserving order.
    return list(dict.fromkeys(indices))


def validate_video_file(video_path: Path) -> tuple[bool, str, dict[str, Any]]:
    """
    Check whether a video file exists, is non-empty, and can be read by OpenCV.

    Returns:
        `(is_valid, message, info)` where `info` contains basic properties
        (`frame_count`, `fps`, `width`, `height`) when readable.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        return False, "File does not exist", {}

    if video_path.stat().st_size == 0:
        return False, "File is empty (0 bytes)", {}

    cv2 = _import_cv2()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return False, "OpenCV could not open video file (corrupted or unsupported codec)", {}

    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        ok, _ = cap.read()
        if not ok:
            return False, "Could not decode the first video frame", {}

        if frame_count <= 0:
            return False, "Reported frame count is 0", {}

        info = {
            "frame_count": frame_count,
            "fps": round(fps, 2),
            "width": width,
            "height": height,
        }
        return True, "OK", info
    finally:
        cap.release()


def extract_frames_from_video(
    video_record: dict[str, Any],
    output_root: Path,
    frames_per_video: int = DEFAULT_FRAMES_PER_VIDEO,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    jpeg_quality: int = 95,
) -> tuple[list[dict[str, Any]], str | None]:
    """
    Validate one video and extract evenly spaced 224x224 JPEG frames.

    Returns:
        `(frame_records, error_message)`. On success `error_message` is None.
        On failure `frame_records` is empty and `error_message` explains why.
    """
    video_path_str = video_record.get("video_path")
    if not video_path_str:
        return [], "Missing video_path (file not found in dataset directory)"

    video_path = Path(video_path_str)
    is_valid, reason, info = validate_video_file(video_path)
    if not is_valid:
        return [], reason

    cv2 = _import_cv2()
    target_width, target_height = image_size
    split = video_record["split"]
    label = video_record["label"]
    video_stem = video_path.stem

    save_dir = Path(output_root) / split / label
    save_dir.mkdir(parents=True, exist_ok=True)

    indices = compute_sample_indices(info["frame_count"], frames_per_video)
    cap = cv2.VideoCapture(str(video_path))
    frame_records: list[dict[str, Any]] = []

    try:
        for seq_idx, source_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, source_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            resized = cv2.resize(
                frame,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
            frame_name = f"{video_stem}_frame_{seq_idx:02d}.jpg"
            frame_path = save_dir / frame_name
            saved = cv2.imwrite(
                str(frame_path),
                resized,
                [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
            )
            if not saved:
                continue

            frame_records.append(
                {
                    "frame_path": str(frame_path),
                    "video_filename": video_record["video_filename"],
                    "original_video": video_record.get("original_video"),
                    "group_id": video_record["group_id"],
                    "label": label,
                    "label_id": video_record["label_id"],
                    "split": split,
                    "frame_index": seq_idx,
                    "source_frame_number": source_idx,
                    "width": target_width,
                    "height": target_height,
                }
            )
    finally:
        cap.release()

    if not frame_records:
        return [], "No frames could be decoded/saved from video"

    return frame_records, None


def save_frame_metadata(frame_records: list[dict[str, Any]], csv_path: Path) -> Path:
    """Save frame-level traceability metadata to CSV."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "frame_path",
        "video_filename",
        "original_video",
        "group_id",
        "label",
        "label_id",
        "split",
        "frame_index",
        "source_frame_number",
        "width",
        "height",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(frame_records)

    return csv_path
