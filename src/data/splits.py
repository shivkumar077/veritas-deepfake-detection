"""
Leakage-free, video-level dataset splitting utilities.

CRITICAL ML RULE:
We NEVER split deepfake data at the individual frame level. If frames from the
same video appear in both training and test sets, the model can memorize the
person's face or background and report falsely high accuracy (data leakage).

This module:
1. Groups each original REAL video with all of its manipulated FAKE variants
   using `group_id`.
2. Assigns each ENTIRE group to exactly one split (`train`, `val`, or `test`).
3. Stratifies groups so the REAL/FAKE ratio stays similar across splits.
4. Provides `verify_no_leakage()` to assert zero overlap across splits.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from src.data.metadata import VideoRecord

VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    """Ensure split ratios are positive and sum to 1.0."""
    for name, value in (
        ("train_ratio", train_ratio),
        ("val_ratio", val_ratio),
        ("test_ratio", test_ratio),
    ):
        if value <= 0.0:
            raise ValueError(f"{name} must be > 0, got {value}.")

    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio} + {val_ratio} + {test_ratio} = {total:.6f}."
        )


def _group_stratum(records: list[VideoRecord]) -> str:
    """
    Assign a simple stratification bucket to a video group.

    Groups are categorized as:
      - 'real_only': contains only REAL videos
      - 'fake_only': contains only FAKE videos (e.g., original missing from sample)
      - 'mixed':     contains an original REAL video and its FAKE variants
    """
    labels = {r.label for r in records}
    if labels == {"REAL"}:
        return "real_only"
    if labels == {"FAKE"}:
        return "fake_only"
    return "mixed"


def _allocate_counts(num_items: int, ratios: dict[str, float]) -> dict[str, int]:
    """
    Compute integer split counts for `num_items` using the largest-remainder method.
    """
    raw = {split: num_items * ratio for split, ratio in ratios.items()}
    counts = {split: int(value) for split, value in raw.items()}
    remainder = num_items - sum(counts.values())

    order = sorted(
        ratios.keys(),
        key=lambda s: (raw[s] - counts[s], ratios[s]),
        reverse=True,
    )
    for i in range(remainder):
        counts[order[i % len(order)]] += 1

    return counts


def create_video_splits(
    records: list[VideoRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Split `VideoRecord` entries into train/val/test without video or pair leakage.

    All videos sharing the same `group_id` are placed into the same split.
    Within each stratification bucket (`real_only`, `fake_only`, `mixed`), groups
    are shuffled deterministically with `seed` and assigned proportionally.

    Returns:
        A list of dicts, each containing all `VideoRecord` fields plus `split`.
    """
    _validate_ratios(train_ratio, val_ratio, test_ratio)
    if not records:
        raise ValueError("Cannot split an empty list of video records.")

    # Step 1: Group records by group_id (keeps original + fake variants together).
    groups: dict[str, list[VideoRecord]] = defaultdict(list)
    for record in records:
        groups[record.group_id].append(record)

    if len(groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct video groups to create train/val/test splits, "
            f"found only {len(groups)}."
        )

    # Step 2: Bucket groups by their label composition for stratification.
    strata: dict[str, list[str]] = defaultdict(list)
    for group_id, group_records in sorted(groups.items()):
        strata[_group_stratum(group_records)].append(group_id)

    rng = random.Random(seed)
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}

    # Step 3: Deterministically assign each group to exactly one split.
    group_to_split: dict[str, str] = {}
    for stratum_name in sorted(strata.keys()):
        group_ids = list(strata[stratum_name])
        rng.shuffle(group_ids)

        counts = _allocate_counts(len(group_ids), ratios)
        idx = 0
        for split_name in VALID_SPLITS:
            take = counts[split_name]
            for gid in group_ids[idx : idx + take]:
                group_to_split[gid] = split_name
            idx += take

    # Step 4: Expand back to per-video rows.
    rows: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda r: r.video_filename):
        row = record.to_dict()
        row["split"] = group_to_split[record.group_id]
        rows.append(row)

    # Step 5: Always verify our own output before returning.
    verify_no_leakage(rows)
    return rows


def verify_no_leakage(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """
    Verify that no `video_filename` or `group_id` appears in more than one split.

    Raises:
        AssertionError: if any video or group leaks across partitions.

    Returns:
        A summary dictionary confirming zero overlaps.
    """
    video_splits: dict[str, set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)
    total_rows = 0

    for row in rows:
        total_rows += 1
        split = row["split"]
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split '{split}' found in row: {row}")

        video_splits[row["video_filename"]].add(split)
        group_splits[row["group_id"]].add(split)

    leaked_videos = {v: sorted(s) for v, s in video_splits.items() if len(s) > 1}
    leaked_groups = {g: sorted(s) for g, s in group_splits.items() if len(s) > 1}

    if leaked_videos or leaked_groups:
        raise AssertionError(
            f"DATA LEAKAGE DETECTED! "
            f"Leaked videos: {leaked_videos} | Leaked groups: {leaked_groups}"
        )

    return {
        "rows_checked": total_rows,
        "unique_videos": len(video_splits),
        "unique_groups": len(group_splits),
        "leaked_videos": 0,
        "leaked_groups": 0,
    }


def summarize_splits(split_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a human-readable summary of counts per split and class."""
    summary: dict[str, Any] = {
        "total_videos": len(split_rows),
        "unique_groups": len({r["group_id"] for r in split_rows}),
        "splits": {},
    }

    for split_name in VALID_SPLITS:
        subset = [r for r in split_rows if r["split"] == split_name]
        real_count = sum(1 for r in subset if r["label"] == "REAL")
        fake_count = sum(1 for r in subset if r["label"] == "FAKE")
        group_count = len({r["group_id"] for r in subset})
        summary["splits"][split_name] = {
            "total": len(subset),
            "REAL": real_count,
            "FAKE": fake_count,
            "groups": group_count,
        }

    return summary


def save_split_outputs(
    split_rows: list[dict[str, Any]],
    output_dir: Path,
    seed: int = 42,
) -> tuple[Path, Path]:
    """
    Save split assignments to `video_splits.csv` and summary to `split_summary.json`.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "video_splits.csv"
    fieldnames = [
        "video_filename",
        "label",
        "label_id",
        "original_video",
        "group_id",
        "metadata_split",
        "split",
        "video_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(split_rows)

    summary = summarize_splits(split_rows)
    summary["seed"] = seed
    json_path = output_dir / "split_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return csv_path, json_path
