"""
DFDC metadata loading and validation utilities.

The official Deepfake Detection Challenge (DFDC) sample dataset ships with a
`metadata.json` file shaped like:

    {
        "aagfhgtpmv.mp4": {
            "label": "FAKE",
            "split": "train",
            "original": "vudstovrck.mp4"
        },
        "vudstovrck.mp4": {
            "label": "REAL",
            "split": "train",
            "original": null
        }
    }

This module reads that file, validates labels, and assigns a `group_id` so that
an original REAL video and all of its manipulated FAKE versions share the same
group during train/validation/test splitting (preventing data leakage).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

# Official binary class mapping used throughout VERITAS.
LABEL_TO_ID: dict[str, int] = {
    "REAL": 0,
    "FAKE": 1,
}
ID_TO_LABEL: dict[int, str] = {v: k for k, v in LABEL_TO_ID.items()}

SUPPORTED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4",)
ARCHIVE_EXTENSIONS: tuple[str, ...] = (".zip", ".tar", ".tar.gz", ".tgz")


@dataclass(frozen=True)
class VideoRecord:
    """Represents one video entry parsed from DFDC metadata.json."""

    video_filename: str
    label: str
    label_id: int
    original_video: str | None
    group_id: str
    metadata_split: str | None
    video_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert this record into a plain dictionary (easy to save as CSV/JSON)."""
        return asdict(self)


def find_metadata_file(search_dir: Path) -> Path | None:
    """
    Search for `metadata.json` inside `search_dir` (direct child or nested).

    Returns the first match found, or None if no metadata.json exists.
    """
    search_dir = Path(search_dir)
    if not search_dir.exists():
        return None

    direct_path = search_dir / "metadata.json"
    if direct_path.is_file():
        return direct_path

    matches = sorted(search_dir.rglob("metadata.json"))
    return matches[0] if matches else None


def find_archives(search_dir: Path) -> list[Path]:
    """Find candidate dataset archives (.zip, .tar, .tar.gz, .tgz) in `search_dir`."""
    search_dir = Path(search_dir)
    if not search_dir.exists():
        return []

    found: list[Path] = []
    for path in sorted(search_dir.iterdir()):
        if not path.is_file():
            continue
        lower_name = path.name.lower()
        if any(lower_name.endswith(ext) for ext in ARCHIVE_EXTENSIONS):
            found.append(path)
    return found


def _resolve_root_group(
    video_name: str,
    original_map: dict[str, str | None],
) -> str:
    """
    Follow the `original` link chain to find the root source video name.

    Example:
        - "orig.mp4" (original=None)       -> group_id = "orig.mp4"
        - "fake1.mp4" (original="orig.mp4") -> group_id = "orig.mp4"
    """
    current = video_name
    visited: set[str] = set()

    while current not in visited:
        visited.add(current)
        parent = original_map.get(current)
        if not parent:
            break
        current = parent

    return current


def load_dfdc_metadata(
    metadata_path: Path,
    video_dir: Path | None = None,
) -> tuple[list[VideoRecord], list[str]]:
    """
    Parse and validate DFDC `metadata.json`.

    Args:
        metadata_path: Path to `metadata.json`.
        video_dir: Optional directory containing the `.mp4` video files.
                   Defaults to the parent directory of `metadata_path`.

    Returns:
        A tuple of `(records, warnings)`:
          - `records`: list of valid `VideoRecord` objects.
          - `warnings`: human-readable validation warnings for bad entries.

    Raises:
        FileNotFoundError: if `metadata_path` does not exist.
        ValueError: if `metadata.json` is invalid JSON or not a JSON object.
    """
    metadata_path = Path(metadata_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.json not found at: {metadata_path}")

    resolved_video_dir = Path(video_dir) if video_dir is not None else metadata_path.parent

    try:
        raw_data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse JSON in {metadata_path}: {exc}") from exc

    if not isinstance(raw_data, dict):
        raise ValueError(
            f"Expected metadata.json to contain a JSON object mapping filenames to "
            f"attributes, got {type(raw_data).__name__}."
        )

    warnings: list[str] = []
    original_map: dict[str, str | None] = {}
    cleaned_entries: list[tuple[str, str, str | None, str | None]] = []

    for filename, info in sorted(raw_data.items()):
        if not isinstance(info, dict):
            warnings.append(f"Skipping '{filename}': metadata value is not an object.")
            continue

        if not str(filename).lower().endswith(SUPPORTED_VIDEO_EXTENSIONS):
            warnings.append(
                f"Skipping '{filename}': unsupported file extension "
                f"(expected {SUPPORTED_VIDEO_EXTENSIONS})."
            )
            continue

        raw_label = info.get("label")
        if not isinstance(raw_label, str):
            warnings.append(f"Skipping '{filename}': missing or non-string label.")
            continue

        label = raw_label.strip().upper()
        if label not in LABEL_TO_ID:
            warnings.append(
                f"Skipping '{filename}': unknown label '{raw_label}' "
                f"(expected REAL or FAKE)."
            )
            continue

        raw_original = info.get("original")
        original = (
            raw_original.strip()
            if isinstance(raw_original, str) and raw_original.strip()
            else None
        )
        metadata_split = info.get("split") if isinstance(info.get("split"), str) else None

        original_map[filename] = original
        cleaned_entries.append((filename, label, original, metadata_split))

    records: list[VideoRecord] = []
    for filename, label, original, metadata_split in cleaned_entries:
        group_id = _resolve_root_group(filename, original_map)
        candidate_path = resolved_video_dir / filename
        video_path = str(candidate_path) if candidate_path.is_file() else None

        records.append(
            VideoRecord(
                video_filename=filename,
                label=label,
                label_id=LABEL_TO_ID[label],
                original_video=original,
                group_id=group_id,
                metadata_split=metadata_split,
                video_path=video_path,
            )
        )

    return records, warnings
