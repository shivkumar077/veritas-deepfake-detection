"""
VERITAS Dataset Preparation Pipeline (CLI).

Runs the full Phase 0/1 preparation workflow on a downloaded DFDC dataset:
  1. Locate and parse `metadata.json`.
  2. Filter to videos that actually exist on disk.
  3. Create leakage-free, group-aware, stratified train/val/test video splits.
  4. Optionally extract evenly spaced 224x224 JPEG frames using OpenCV.
  5. Save CSV/JSON manifests and verify zero video/group leakage across splits.

Example usage (once DFDC is placed in data/raw/):
    python -m src.data.pipeline --raw-dir data/raw --output-dir data/processed
    python -m src.data.pipeline --raw-dir data/raw --output-dir data/processed --extract-frames --frames-per-video 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data.metadata import find_metadata_file, load_dfdc_metadata
from src.data.splits import (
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
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VERITAS DFDC dataset preparation pipeline (leakage-free)."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing extracted DFDC videos and metadata.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory where splits, manifests, and extracted frames are saved.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Fraction of video groups assigned to training (default: 0.70).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Fraction of video groups assigned to validation (default: 0.15).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Fraction of video groups assigned to testing (default: 0.15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits (default: 42).",
    )
    parser.add_argument(
        "--extract-frames",
        action="store_true",
        help="Extract 224x224 JPEG frames using OpenCV after creating splits.",
    )
    parser.add_argument(
        "--frames-per-video",
        type=int,
        default=DEFAULT_FRAMES_PER_VIDEO,
        help=f"Number of frames to extract per video (default: {DEFAULT_FRAMES_PER_VIDEO}).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE[0],
        help=f"Square frame size in pixels (default: {DEFAULT_IMAGE_SIZE[0]}).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    metadata_path = find_metadata_file(args.raw_dir)
    if metadata_path is None:
        print(
            "[ERROR] Could not find metadata.json in "
            f"'{args.raw_dir}'.\n"
            "Please download and extract the DFDC sample dataset first.\n"
            "Instructions: reports/dataset_access_guide.md"
        )
        return 1

    print(f"[INFO] Found metadata: {metadata_path}")
    records, warnings = load_dfdc_metadata(metadata_path)
    for w in warnings:
        print(f"[WARN] {w}")

    available_records = [r for r in records if r.video_path is not None]
    missing_count = len(records) - len(available_records)
    print(
        f"[INFO] Metadata entries: {len(records)} | "
        f"Available MP4s: {len(available_records)} | Missing: {missing_count}"
    )

    if len(available_records) < 3:
        print(
            "[ERROR] Not enough available videos to build train/val/test splits. "
            "Check that the DFDC MP4 files are extracted next to metadata.json."
        )
        return 1

    split_rows = create_video_splits(
        available_records,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    csv_path, json_path = save_split_outputs(split_rows, args.output_dir, seed=args.seed)
    summary = summarize_splits(split_rows)

    print(f"[OK] Saved video splits to: {csv_path}")
    print(f"[OK] Saved split summary to: {json_path}")
    print(json.dumps(summary, indent=2))

    if args.extract_frames:
        frames_root = args.output_dir / "frames"
        all_frame_records = []
        skipped_videos = []

        image_size = (args.image_size, args.image_size)
        for row in split_rows:
            frame_records, error, _frame_failures = extract_frames_from_video(
                row,
                output_root=frames_root,
                frames_per_video=args.frames_per_video,
                image_size=image_size,
            )
            if error:
                skipped_videos.append({"video": row["video_filename"], "reason": error})
            else:
                all_frame_records.extend(frame_records)

        if all_frame_records:
            leakage_report = verify_no_leakage(all_frame_records)
            frames_csv = save_frame_metadata(
                all_frame_records, args.output_dir / "frames_metadata.csv"
            )
            print(f"[OK] Extracted {len(all_frame_records)} frames to: {frames_root}")
            print(f"[OK] Saved frame metadata to: {frames_csv}")
            print(f"[OK] Leakage check passed: {leakage_report}")
        else:
            print("[WARN] No frames were extracted.")

        if skipped_videos:
            skipped_path = args.output_dir / "skipped_videos.json"
            skipped_path.write_text(json.dumps(skipped_videos, indent=2), encoding="utf-8")
            print(f"[WARN] Skipped {len(skipped_videos)} unreadable video(s). See: {skipped_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
