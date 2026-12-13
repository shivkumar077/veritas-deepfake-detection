"""
Full DFDC dataset integrity checker for VERITAS Phase 1.

Reads metadata.json from `C:\VERITAS_DATA\raw\train_sample_videos`, verifies
every referenced MP4 exists, counts REAL/FAKE labels and source groups, opens
and decodes the first frame of every video with OpenCV, records any unreadable
videos separately, and saves `reports/dataset_integrity.json`.

Does NOT extract frames, modify dataset files, or train any model.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# Ensure `src` is importable when executed directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.metadata import SUPPORTED_VIDEO_EXTENSIONS, load_dfdc_metadata
from src.preprocessing.frame_extractor import validate_video_file

DATASET_DIR = Path(r"C:\VERITAS_DATA\raw\train_sample_videos")
METADATA_PATH = DATASET_DIR / "metadata.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_integrity.json"


def main() -> int:
    if not DATASET_DIR.exists():
        print(f"[ERROR] Dataset directory not found: {DATASET_DIR}")
        return 1

    if not METADATA_PATH.is_file():
        print(f"[ERROR] metadata.json not found: {METADATA_PATH}")
        return 1

    records, warnings = load_dfdc_metadata(METADATA_PATH, video_dir=DATASET_DIR)
    total_meta = len(records)
    real_meta = sum(1 for r in records if r.label == "REAL")
    fake_meta = sum(1 for r in records if r.label == "FAKE")

    present_records = [r for r in records if r.video_path is not None]
    missing_files = sorted(r.video_filename for r in records if r.video_path is None)

    disk_mp4s = {
        p.name
        for p in DATASET_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    }
    meta_mp4s = {r.video_filename for r in records}
    extra_mp4s = sorted(disk_mp4s - meta_mp4s)

    readable_videos: list[dict[str, object]] = []
    unreadable_videos: list[dict[str, object]] = []
    resolutions: Counter[str] = Counter()
    fps_values: Counter[float] = Counter()

    for idx, rec in enumerate(present_records, start=1):
        vpath = Path(rec.video_path)  # type: ignore[arg-type]
        ok, reason, info = validate_video_file(vpath)
        if ok:
            res_key = f"{info['width']}x{info['height']}"
            resolutions[res_key] += 1
            fps_values[info["fps"]] += 1
            readable_videos.append(
                {
                    "video_filename": rec.video_filename,
                    "label": rec.label,
                    "original_video": rec.original_video,
                    "group_id": rec.group_id,
                    "size_bytes": vpath.stat().st_size,
                    **info,
                }
            )
        else:
            unreadable_videos.append(
                {
                    "video_filename": rec.video_filename,
                    "label": rec.label,
                    "original_video": rec.original_video,
                    "group_id": rec.group_id,
                    "size_bytes": vpath.stat().st_size if vpath.exists() else 0,
                    "reason": reason,
                }
            )

        if idx % 100 == 0 or idx == len(present_records):
            print(
                f"[PROGRESS] Checked {idx}/{len(present_records)} | "
                f"readable={len(readable_videos)} unreadable={len(unreadable_videos)}",
                flush=True,
            )

    usable_real = sum(1 for v in readable_videos if v["label"] == "REAL")
    usable_fake = sum(1 for v in readable_videos if v["label"] == "FAKE")
    unique_groups_all = len({r.group_id for r in present_records})
    unique_groups_usable = len({str(v["group_id"]) for v in readable_videos})
    total_size_bytes = sum(
        (DATASET_DIR / p).stat().st_size
        for p in disk_mp4s
        if (DATASET_DIR / p).is_file()
    )

    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_directory": str(DATASET_DIR),
        "metadata_path": str(METADATA_PATH),
        "metadata_warnings": warnings,
        "counts": {
            "metadata_entries": total_meta,
            "metadata_real": real_meta,
            "metadata_fake": fake_meta,
            "present_on_disk": len(present_records),
            "missing_on_disk": len(missing_files),
            "extra_untracked_mp4s": len(extra_mp4s),
            "readable_videos": len(readable_videos),
            "readable_real": usable_real,
            "readable_fake": usable_fake,
            "unreadable_videos": len(unreadable_videos),
            "unique_groups_present": unique_groups_all,
            "unique_groups_readable": unique_groups_usable,
        },
        "total_video_bytes_on_disk": total_size_bytes,
        "resolution_distribution": dict(resolutions.most_common()),
        "fps_distribution": {str(k): v for k, v in fps_values.most_common()},
        "missing_files": missing_files,
        "extra_untracked_mp4s": extra_mp4s,
        "unreadable_videos": unreadable_videos,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== DATASET INTEGRITY SUMMARY ===")
    print(json.dumps({k: report[k] for k in ("counts", "resolution_distribution", "fps_distribution", "missing_files", "unreadable_videos")}, indent=2))
    print(f"\n[OK] Saved report to: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
