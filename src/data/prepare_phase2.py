r"""
VERITAS Phase 2 Dataset Preparation Runner.

Performs:
  1. Full dataset integrity recheck on C:\VERITAS_DATA\raw\train_sample_videos
     (explicitly reporting the three previously empty files).
  2. Leakage-free, group-aware, stratified video-level splitting (70/15/15).
  3. Extraction of 5 evenly spaced 224x224 RGB frames per usable video into
     data/processed/frames/<split>/<label>/.
  4. Video-level and frame-level data leakage verification.
  5. Saving of reproducible manifests and reports/preprocessing_report.json.

Refuses to silently overwrite existing manifests unless --force is supplied.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.metadata import load_dfdc_metadata
from src.data.splits import (
    VALID_SPLITS,
    create_video_splits,
    save_split_outputs,
    summarize_splits,
    verify_no_leakage,
)
from src.preprocessing.frame_extractor import (
    DEFAULT_FRAMES_PER_VIDEO,
    DEFAULT_IMAGE_SIZE,
    extract_frames_from_video,
    save_frame_metadata,
    validate_video_file,
)

DEFAULT_RAW_DIR = Path(r"C:\VERITAS_DATA\raw\train_sample_videos")
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "preprocessing_report.json"
WATCHED_FILES = ("crezycjqyk.mp4", "crzfebnfgb.mp4", "cthdnahrkh.mp4")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VERITAS Phase 2: integrity recheck, leakage-free splits, frame extraction."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--frames-per-video", type=int, default=DEFAULT_FRAMES_PER_VIDEO)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE[0])
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting existing split/frame manifests.",
    )
    return parser.parse_args()


def _check_no_overwrite(paths: list[Path], force: bool) -> None:
    if force:
        return
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to silently overwrite existing manifest(s): "
            + ", ".join(existing)
            + ". Re-run with --force to replace intentionally."
        )


def main() -> int:
    args = parse_args()
    metadata_path = args.raw_dir / "metadata.json"
    if not metadata_path.is_file():
        print(f"[ERROR] metadata.json not found at: {metadata_path}")
        return 1

    video_splits_csv = args.processed_dir / "video_splits.csv"
    split_summary_json = args.processed_dir / "split_summary.json"
    frames_csv = args.processed_dir / "frames_metadata.csv"
    _check_no_overwrite([video_splits_csv, split_summary_json, frames_csv], args.force)

    print("[STEP 1] Rechecking dataset integrity across all metadata entries...", flush=True)
    records, warnings = load_dfdc_metadata(metadata_path, video_dir=args.raw_dir)
    usable_records = []
    video_info_map: dict[str, dict[str, Any]] = {}
    unreadable_videos: list[dict[str, Any]] = []
    watched_status: list[dict[str, Any]] = []

    for idx, rec in enumerate(records, start=1):
        if rec.video_path is None:
            entry = {
                "video_filename": rec.video_filename,
                "label": rec.label,
                "original_video": rec.original_video,
                "group_id": rec.group_id,
                "size_bytes": 0,
                "reason": "Missing file on disk",
            }
            unreadable_videos.append(entry)
            if rec.video_filename in WATCHED_FILES:
                watched_status.append({**entry, "readable": False})
            continue

        vpath = Path(rec.video_path)
        size_bytes = vpath.stat().st_size if vpath.exists() else 0
        ok, reason, info = validate_video_file(vpath)
        if ok:
            usable_records.append(rec)
            video_info_map[rec.video_filename] = info
            if rec.video_filename in WATCHED_FILES:
                watched_status.append(
                    {
                        "video_filename": rec.video_filename,
                        "label": rec.label,
                        "size_bytes": size_bytes,
                        "readable": True,
                        "reason": "OK",
                    }
                )
        else:
            entry = {
                "video_filename": rec.video_filename,
                "label": rec.label,
                "original_video": rec.original_video,
                "group_id": rec.group_id,
                "size_bytes": size_bytes,
                "reason": reason,
            }
            unreadable_videos.append(entry)
            if rec.video_filename in WATCHED_FILES:
                watched_status.append({**entry, "readable": False})

        if idx % 100 == 0 or idx == len(records):
            print(
                f"  Checked {idx}/{len(records)} | usable={len(usable_records)} unreadable={len(unreadable_videos)}",
                flush=True,
            )

    print("[STEP 2] Creating leakage-free 70/15/15 group-level video splits...", flush=True)
    split_rows = create_video_splits(
        usable_records,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    video_leakage = verify_no_leakage(split_rows)
    save_split_outputs(split_rows, args.processed_dir, seed=args.seed)
    split_summary = summarize_splits(split_rows)

    total_usable = len(split_rows)
    actual_proportions = {
        s: round(split_summary["splits"][s]["total"] / total_usable, 4)
        for s in VALID_SPLITS
    }
    print(f"  Video split summary: {split_summary['splits']}", flush=True)
    print(f"  Actual proportions:  {actual_proportions}", flush=True)

    print(
        f"[STEP 3] Extracting {args.frames_per_video} evenly spaced "
        f"{args.image_size}x{args.image_size} RGB frames per video...",
        flush=True,
    )
    frames_root = args.processed_dir / "frames"
    all_frame_records: list[dict[str, Any]] = []
    video_extraction_failures: list[dict[str, Any]] = []
    frame_extraction_failures: list[dict[str, Any]] = []
    image_size = (args.image_size, args.image_size)

    for idx, row in enumerate(split_rows, start=1):
        frame_records, video_err, per_frame_errs = extract_frames_from_video(
            row,
            output_root=frames_root,
            frames_per_video=args.frames_per_video,
            image_size=image_size,
            skip_existing=True,
            video_info=video_info_map.get(row["video_filename"]),
        )
        if video_err:
            video_extraction_failures.append(
                {
                    "video_filename": row["video_filename"],
                    "label": row["label"],
                    "split": row["split"],
                    "reason": video_err,
                }
            )
        else:
            all_frame_records.extend(frame_records)
        frame_extraction_failures.extend(per_frame_errs)

        if idx % 50 == 0 or idx == len(split_rows):
            print(
                f"  Processed {idx}/{len(split_rows)} videos | "
                f"frames={len(all_frame_records)} | "
                f"video_failures={len(video_extraction_failures)} | "
                f"frame_failures={len(frame_extraction_failures)}",
                flush=True,
            )

    print("[STEP 4] Verifying zero leakage on frame manifest...", flush=True)
    frame_leakage = verify_no_leakage(all_frame_records)
    save_frame_metadata(all_frame_records, frames_csv)

    frames_per_split: dict[str, dict[str, int]] = {}
    for s in VALID_SPLITS:
        subset = [r for r in all_frame_records if r["split"] == s]
        label_counts = Counter(r["label"] for r in subset)
        frames_per_split[s] = {
            "total": len(subset),
            "REAL": label_counts.get("REAL", 0),
            "FAKE": label_counts.get("FAKE", 0),
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dataset_dir": str(args.raw_dir),
        "processed_dir": str(args.processed_dir),
        "frames_dir": str(frames_root),
        "manifests": {
            "video_splits_csv": str(video_splits_csv),
            "split_summary_json": str(split_summary_json),
            "frames_metadata_csv": str(frames_csv),
        },
        "configuration": {
            "seed": args.seed,
            "target_ratios": {
                "train": args.train_ratio,
                "val": args.val_ratio,
                "test": args.test_ratio,
            },
            "frames_per_video": args.frames_per_video,
            "image_size": [args.image_size, args.image_size],
            "color_space": "RGB",
            "format": "JPEG",
            "sampling_method": "evenly_spaced_across_video",
        },
        "dataset_counts": {
            "total_metadata_entries": len(records),
            "metadata_real": sum(1 for r in records if r.label == "REAL"),
            "metadata_fake": sum(1 for r in records if r.label == "FAKE"),
            "metadata_warnings": warnings,
            "usable_videos": len(usable_records),
            "usable_real": sum(1 for r in usable_records if r.label == "REAL"),
            "usable_fake": sum(1 for r in usable_records if r.label == "FAKE"),
            "unreadable_videos": len(unreadable_videos),
            "unique_groups_usable": split_summary["unique_groups"],
        },
        "watched_previously_empty_files": watched_status,
        "unreadable_videos": unreadable_videos,
        "splits": {
            "video_counts": split_summary["splits"],
            "actual_proportions": actual_proportions,
            "proportion_note": (
                "Splits are assigned at the source-group level (keeping original REAL videos "
                "together with all manipulated FAKE variants) and stratified by group type "
                "(real_only, fake_only, mixed). Minor deviations from 70/15/15 occur because "
                "different groups contain different numbers of videos."
            ),
        },
        "frames": {
            "total_extracted": len(all_frame_records),
            "per_split": frames_per_split,
            "video_extraction_failures": video_extraction_failures,
            "frame_extraction_failures": frame_extraction_failures,
        },
        "leakage_verification": {
            "video_level": video_leakage,
            "frame_level": frame_leakage,
            "passed": (
                video_leakage["leaked_videos"] == 0
                and video_leakage["leaked_groups"] == 0
                and frame_leakage["leaked_videos"] == 0
                and frame_leakage["leaked_groups"] == 0
            ),
        },
    }

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved preprocessing report to: {args.report_path}", flush=True)
    print(json.dumps(
        {
            "dataset_counts": report["dataset_counts"],
            "actual_proportions": actual_proportions,
            "video_counts": split_summary["splits"],
            "frames_total": len(all_frame_records),
            "frames_per_split": frames_per_split,
            "video_extraction_failures": len(video_extraction_failures),
            "frame_extraction_failures": len(frame_extraction_failures),
            "leakage_passed": report["leakage_verification"]["passed"],
        },
        indent=2,
    ), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
