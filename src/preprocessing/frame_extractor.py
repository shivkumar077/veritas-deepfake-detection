"""
Video validation and frame extraction utilities using OpenCV + Pillow.

Each video is validated before extraction so unreadable or corrupted files are
skipped gracefully and logged instead of crashing the pipeline.

Extracted frames are:
  - Sampled evenly across the video (configurable count).
  - Resized to 224x224 pixels (MobileNetV2 default input size).
  - Explicitly converted from OpenCV BGR to RGB and saved as JPEG via Pillow.
  - Saved under `<output_dir>/<split>/<label>/<video_stem>_frame_XX.jpg`.
  - Recorded in a metadata manifest that links every frame back to its source
    video, label, split, frame index, timestamp, and group_id.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

DEFAULT_IMAGE_SIZE: tuple[int, int] = (224, 224)
DEFAULT_FRAMES_PER_VIDEO: int = 5

FRAME_MANIFEST_FIELDS: tuple[str, ...] = (
    "image_path",
    "video_filename",
    "label",
    "split",
    "frame_index",
    "timestamp_seconds",
    "group_id",
    "original_video",
    "label_id",
    "source_frame_number",
    "width",
    "height",
)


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


def _import_pil_image() -> Any:
    """Import Pillow lazily with a helpful message if it is not installed yet."""
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Pillow is required for saving RGB JPEG frames. Install with:\n"
            "    pip install -r requirements.txt"
        ) from exc
    return Image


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
    skip_existing: bool = True,
    video_info: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], str | None, list[dict[str, Any]]]:
    """
    Validate one video and extract evenly spaced 224x224 RGB JPEG frames.

    Returns:
        `(frame_records, video_error, frame_failures)`:
          - `frame_records`: list of dicts matching `FRAME_MANIFEST_FIELDS`.
          - `video_error`: error string if the whole video failed, else None.
          - `frame_failures`: list of per-frame decode/save failure dicts.
    """
    video_path_str = video_record.get("video_path")
    if not video_path_str:
        return [], "Missing video_path (file not found in dataset directory)", []

    video_path = Path(video_path_str)
    if video_info is None:
        is_valid, reason, info = validate_video_file(video_path)
        if not is_valid:
            return [], reason, []
    else:
        info = video_info

    cv2 = _import_cv2()
    pil_image = _import_pil_image()

    target_width, target_height = image_size
    split = video_record["split"]
    label = video_record["label"]
    video_stem = video_path.stem
    fps = float(info.get("fps") or 0.0)

    save_dir = Path(output_root) / split / label
    save_dir.mkdir(parents=True, exist_ok=True)

    indices = compute_sample_indices(int(info["frame_count"]), frames_per_video)
    cap: Any | None = None
    frame_records: list[dict[str, Any]] = []
    frame_failures: list[dict[str, Any]] = []

    try:
        for seq_idx, source_idx in enumerate(indices):
            frame_name = f"{video_stem}_frame_{seq_idx:02d}.jpg"
            frame_path = save_dir / frame_name
            timestamp_seconds = round(source_idx / fps, 3) if fps > 0 else 0.0

            # Avoid duplicate extraction when a valid frame file already exists.
            if skip_existing and frame_path.is_file() and frame_path.stat().st_size > 0:
                frame_records.append(
                    {
                        "image_path": str(frame_path),
                        "video_filename": video_record["video_filename"],
                        "label": label,
                        "split": split,
                        "frame_index": seq_idx,
                        "timestamp_seconds": timestamp_seconds,
                        "group_id": video_record["group_id"],
                        "original_video": video_record.get("original_video"),
                        "label_id": video_record["label_id"],
                        "source_frame_number": source_idx,
                        "width": target_width,
                        "height": target_height,
                    }
                )
                continue

            if cap is None:
                cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    return [], "OpenCV could not reopen video file for frame extraction", []

            cap.set(cv2.CAP_PROP_POS_FRAMES, source_idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None or frame_bgr.size == 0:
                frame_failures.append(
                    {
                        "video_filename": video_record["video_filename"],
                        "frame_index": seq_idx,
                        "source_frame_number": source_idx,
                        "reason": "Failed to decode frame",
                    }
                )
                continue

            # Resize and explicitly convert OpenCV BGR -> RGB before saving via Pillow.
            resized_bgr = cv2.resize(
                frame_bgr,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
            resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
            try:
                pil_image.fromarray(resized_rgb, mode="RGB").save(
                    frame_path,
                    format="JPEG",
                    quality=jpeg_quality,
                )
            except Exception as exc:  # noqa: BLE001
                frame_failures.append(
                    {
                        "video_filename": video_record["video_filename"],
                        "frame_index": seq_idx,
                        "source_frame_number": source_idx,
                        "reason": f"Failed to save frame JPEG: {exc}",
                    }
                )
                continue

            frame_records.append(
                {
                    "image_path": str(frame_path),
                    "video_filename": video_record["video_filename"],
                    "label": label,
                    "split": split,
                    "frame_index": seq_idx,
                    "timestamp_seconds": timestamp_seconds,
                    "group_id": video_record["group_id"],
                    "original_video": video_record.get("original_video"),
                    "label_id": video_record["label_id"],
                    "source_frame_number": source_idx,
                    "width": target_width,
                    "height": target_height,
                }
            )
    finally:
        if cap is not None:
            cap.release()

    if not frame_records:
        return [], "No frames could be decoded/saved from video", frame_failures

    return frame_records, None, frame_failures


def save_frame_metadata(frame_records: list[dict[str, Any]], csv_path: Path) -> Path:
    """Save frame-level traceability metadata to CSV."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(FRAME_MANIFEST_FIELDS))
        writer.writeheader()
        writer.writerows(frame_records)

    return csv_path
