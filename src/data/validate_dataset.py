"""
DFDC Dataset Validation Script.

Checks whether the DFDC sample dataset is ready in `data/raw/`:
  - Looks for downloaded archives (.zip / .tar / .tar.gz) or extracted files.
  - Locates `metadata.json`.
  - Validates labels (`REAL` / `FAKE`) and counts classes.
  - Reports missing video files referenced in metadata.json.
  - Reports untracked extra `.mp4` files.
  - Optionally validates OpenCV video readability (`--check-readability`).
  - Exits cleanly with a helpful message if the dataset is unavailable.

Usage:
    python -m src.data.validate_dataset
    python -m src.data.validate_dataset --raw-dir data/raw --check-readability
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.data.metadata import (
    SUPPORTED_VIDEO_EXTENSIONS,
    find_archives,
    find_metadata_file,
    load_dfdc_metadata,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate that the DFDC sample dataset is downloaded and usable."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Path to the raw dataset directory (default: data/raw).",
    )
    parser.add_argument(
        "--check-readability",
        action="store_true",
        help="Open every available MP4 with OpenCV to check for corruption.",
    )
    return parser.parse_args()


def validate_dataset(raw_dir: Path, check_readability: bool = False) -> int:
    """Run dataset validation checks and print a structured summary."""
    raw_dir = Path(raw_dir)
    print("=" * 60)
    print("VERITAS — DFDC Dataset Validation")
    print("=" * 60)
    print(f"Checking directory: {raw_dir.resolve()}")

    if not raw_dir.exists():
        print(f"\n[ERROR] Directory not found: {raw_dir}")
        print("Next step: Follow reports/dataset_access_guide.md to set up data/raw/.")
        return 1

    archives = find_archives(raw_dir)
    metadata_path = find_metadata_file(raw_dir)

    if archives:
        print(f"\n[INFO] Found {len(archives)} archive file(s):")
        for archive in archives:
            size_mb = archive.stat().st_size / (1024 * 1024)
            print(f"  - {archive.name} ({size_mb:.1f} MB)")

    if metadata_path is None:
        print("\n[ERROR] DFDC dataset is NOT ready: metadata.json was not found.")
        if archives:
            print(
                "An archive was found in data/raw/, but it has not been extracted yet.\n"
                "Please extract the archive inside data/raw/ and re-run this script."
            )
        else:
            print(
                "No dataset archive or extracted DFDC files were found in data/raw/.\n"
                "Next steps:\n"
                "  1. Read reports/dataset_access_guide.md\n"
                "  2. Download the DFDC sample dataset from Kaggle\n"
                "  3. Place and extract it into data/raw/\n"
                "  4. Re-run: python -m src.data.validate_dataset"
            )
        return 1

    video_dir = metadata_path.parent
    print(f"\n[OK] Found metadata.json: {metadata_path}")
    print(f"[INFO] Video directory:    {video_dir}")

    try:
        records, warnings = load_dfdc_metadata(metadata_path, video_dir=video_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[ERROR] Invalid metadata.json: {exc}")
        return 1

    if warnings:
        print(f"\n[WARN] {len(warnings)} metadata warning(s):")
        for msg in warnings[:10]:
            print(f"  - {msg}")
        if len(warnings) > 10:
            print(f"  ... and {len(warnings) - 10} more.")

    total_meta = len(records)
    real_meta = sum(1 for r in records if r.label == "REAL")
    fake_meta = sum(1 for r in records if r.label == "FAKE")

    present_records = [r for r in records if r.video_path is not None]
    missing_records = [r for r in records if r.video_path is None]
    unique_groups = len({r.group_id for r in present_records})

    disk_mp4s = {
        p.name
        for p in video_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    }
    meta_mp4s = {r.video_filename for r in records}
    extra_mp4s = sorted(disk_mp4s - meta_mp4s)

    unreadable: list[tuple[str, str]] = []
    if check_readability and present_records:
        from src.preprocessing.frame_extractor import validate_video_file

        print("\n[INFO] Checking MP4 readability with OpenCV...")
        for rec in present_records:
            ok, reason, _ = validate_video_file(Path(rec.video_path))  # type: ignore[arg-type]
            if not ok:
                unreadable.append((rec.video_filename, reason))

    usable_count = len(present_records) - len(unreadable)
    usable_real = sum(
        1
        for r in present_records
        if r.label == "REAL" and r.video_filename not in {u[0] for u in unreadable}
    )
    usable_fake = sum(
        1
        for r in present_records
        if r.label == "FAKE" and r.video_filename not in {u[0] for u in unreadable}
    )

    print("\n" + "-" * 60)
    print("DATASET SUMMARY")
    print("-" * 60)
    print(f"Metadata entries (valid) : {total_meta}")
    print(f"  - REAL in metadata     : {real_meta}")
    print(f"  - FAKE in metadata     : {fake_meta}")
    print(f"Videos present on disk   : {len(present_records)}")
    print(f"Videos missing on disk   : {len(missing_records)}")
    print(f"Untracked extra MP4s     : {len(extra_mp4s)}")
    print(f"Unique source groups     : {unique_groups}")
    if check_readability:
        print(f"Unreadable/corrupted     : {len(unreadable)}")
    print(f"Usable videos            : {usable_count} (REAL: {usable_real}, FAKE: {usable_fake})")
    print("-" * 60)

    if missing_records:
        sample_missing = ", ".join(r.video_filename for r in missing_records[:5])
        print(f"[WARN] Example missing files: {sample_missing}")

    if unreadable:
        print("[WARN] Unreadable files detected:")
        for fname, reason in unreadable[:5]:
            print(f"  - {fname}: {reason}")

    if usable_count == 0:
        print("\n[ERROR] No usable videos found. Dataset is NOT ready for preprocessing.")
        return 1

    print("\n[OK] Dataset validation complete.")
    return 0


def main() -> int:
    args = parse_args()
    return validate_dataset(args.raw_dir, check_readability=args.check_readability)


if __name__ == "__main__":
    sys.exit(main())
