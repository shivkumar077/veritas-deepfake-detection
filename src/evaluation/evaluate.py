"""
VERITAS Phase 3B — Held-Out Test Evaluation & Video-Level Aggregation.

Evaluates the saved MobileNetV2 best-validation checkpoint (`models/mobilenetv2_best.keras`)
STRICTLY on the held-out `test` split from `data/processed/frames_metadata.csv`.

Produces:
  - Frame-level metrics: reports/test_metrics.json
  - Frame-level predictions: reports/test_predictions.csv
  - Video-level metrics: reports/video_level_metrics.json
  - Plots under reports/figures/:
      * frame_confusion_matrix.png
      * video_confusion_matrix.png
      * roc_curve.png
      * pr_curve.png
      * video_prob_distribution.png

Does NOT modify the model or tune any threshold using test results.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_IMAGE_SIZE
from src.data.metadata import LABEL_TO_ID
from src.data.splits import verify_no_leakage
from src.training.data_loader import build_tf_dataset
from src.training.model import POSITIVE_CLASS_ID, POSITIVE_CLASS_NAME

DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "frames_metadata.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv2_best.keras"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_THRESHOLD = 0.5


def load_test_manifest_only(
    manifest_path: Path,
    verify_paths: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Load ONLY the held-out `test` partition after verifying zero leakage across
    the entire manifest.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frame manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    if not all_rows:
        raise ValueError(f"Frame manifest is empty: {manifest_path}")

    leakage = verify_no_leakage(all_rows)
    test_rows: list[dict[str, Any]] = []
    train_val_excluded = 0

    for row in all_rows:
        split = row["split"]
        if split == "test":
            label = row["label"].strip().upper()
            if label not in LABEL_TO_ID:
                raise ValueError(f"Unknown label '{label}' in manifest row: {row}")
            test_rows.append(
                {
                    **row,
                    "label": label,
                    "label_id": LABEL_TO_ID[label],
                }
            )
        elif split in ("train", "val"):
            train_val_excluded += 1
        else:
            raise ValueError(f"Unexpected split '{split}' in manifest.")

    if not test_rows:
        raise ValueError(f"No test rows found in manifest: {manifest_path}")

    if verify_paths:
        missing = [r["image_path"] for r in test_rows if not Path(r["image_path"]).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} test frame file(s) missing on disk (first: {missing[0]})."
            )

    counts = Counter(r["label"] for r in test_rows)
    summary = {
        "manifest_path": str(manifest_path),
        "total_manifest_rows": len(all_rows),
        "train_val_rows_excluded": train_val_excluded,
        "leakage_check": leakage,
        "test_frames": len(test_rows),
        "test_real_frames": counts.get("REAL", 0),
        "test_fake_frames": counts.get("FAKE", 0),
        "unique_test_videos": len({r["video_filename"] for r in test_rows}),
        "unique_test_groups": len({r["group_id"] for r in test_rows}),
    }
    return test_rows, summary


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    level: str = "frame",
) -> dict[str, Any]:
    """Compute binary classification metrics with FAKE (1) as positive class."""
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    preds = (yp >= threshold).astype(np.int32)

    cm = confusion_matrix(yt, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    roc_auc: float | None = None
    if len(np.unique(yt)) == 2:
        roc_auc = round(float(roc_auc_score(yt, yp)), 6)

    cls_report = classification_report(
        yt,
        preds,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "level": level,
        "split": "test",
        "positive_class": POSITIVE_CLASS_NAME,
        "positive_class_id": POSITIVE_CLASS_ID,
        "threshold": threshold,
        "samples": int(len(yt)),
        "accuracy": round(float(accuracy_score(yt, preds)), 6),
        "precision": round(float(precision_score(yt, preds, pos_label=1, zero_division=0)), 6),
        "recall": round(float(recall_score(yt, preds, pos_label=1, zero_division=0)), 6),
        "f1_score": round(float(f1_score(yt, preds, pos_label=1, zero_division=0)), 6),
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "labels": ["REAL (0)", "FAKE (1)"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn_real_correct": tn,
            "fp_real_as_fake": fp,
            "fn_fake_as_real": fn,
            "tp_fake_correct": tp,
        },
        "classification_report": cls_report,
    }


def aggregate_video_predictions(
    frame_predictions: list[dict[str, Any]],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[dict[str, Any]]:
    """
    Aggregate frame-level FAKE probabilities into exactly ONE row per video.

    Computes mean, median, and standard deviation of frame FAKE probabilities,
    and applies `threshold` to the mean probability.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in frame_predictions:
        grouped[row["video_filename"]].append(row)

    video_rows: list[dict[str, Any]] = []
    for video_filename in sorted(grouped.keys()):
        items = grouped[video_filename]
        labels = {int(item["actual_label_id"]) for item in items}
        if len(labels) != 1:
            raise ValueError(
                f"Inconsistent labels found for video '{video_filename}': {labels}"
            )
        group_ids = {item["group_id"] for item in items}
        if len(group_ids) != 1:
            raise ValueError(
                f"Inconsistent group_id found for video '{video_filename}': {group_ids}"
            )

        probs = np.asarray([float(item["predicted_probability"]) for item in items], dtype=np.float64)
        mean_prob = float(np.mean(probs))
        median_prob = float(np.median(probs))
        std_prob = float(np.std(probs))
        actual_id = next(iter(labels))
        pred_id = 1 if mean_prob >= threshold else 0

        video_rows.append(
            {
                "video_filename": video_filename,
                "group_id": next(iter(group_ids)),
                "frame_count": len(items),
                "actual_label_id": actual_id,
                "actual_label": "FAKE" if actual_id == 1 else "REAL",
                "mean_fake_probability": round(mean_prob, 6),
                "median_fake_probability": round(median_prob, 6),
                "std_fake_probability": round(std_prob, 6),
                "predicted_label_id": pred_id,
                "predicted_label": "FAKE" if pred_id == 1 else "REAL",
            }
        )

    return video_rows


def _plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred REAL (0)", "Pred FAKE (1)"],
        yticklabels=["True REAL (0)", "True FAKE (1)"],
        cbar=False,
    )
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_evaluation_plots(
    frame_y_true: np.ndarray,
    frame_y_prob: np.ndarray,
    frame_cm: np.ndarray,
    video_y_true: np.ndarray,
    video_y_prob: np.ndarray,
    video_cm: np.ndarray,
    figures_dir: Path,
) -> list[str]:
    """Generate and save all Phase 3B evaluation figures under `figures_dir`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    frame_cm_path = figures_dir / "frame_confusion_matrix.png"
    _plot_confusion_matrix(
        frame_cm,
        "VERITAS — Frame-Level Test Confusion Matrix (thr=0.5)",
        frame_cm_path,
    )
    saved.append(str(frame_cm_path))

    video_cm_path = figures_dir / "video_confusion_matrix.png"
    _plot_confusion_matrix(
        video_cm,
        "VERITAS — Video-Level Test Confusion Matrix (thr=0.5)",
        video_cm_path,
    )
    saved.append(str(video_cm_path))

    # ROC curve (both frame-level and video-level)
    if len(np.unique(frame_y_true)) == 2 and len(np.unique(video_y_true)) == 2:
        roc_path = figures_dir / "roc_curve.png"
        f_fpr, f_tpr, _ = roc_curve(frame_y_true, frame_y_prob)
        f_auc = roc_auc_score(frame_y_true, frame_y_prob)
        v_fpr, v_tpr, _ = roc_curve(video_y_true, video_y_prob)
        v_auc = roc_auc_score(video_y_true, video_y_prob)

        plt.figure(figsize=(6.5, 5))
        plt.plot(f_fpr, f_tpr, label=f"Frame-level (AUC = {f_auc:.3f})", linewidth=2)
        plt.plot(v_fpr, v_tpr, label=f"Video-level mean (AUC = {v_auc:.3f})", linewidth=2)
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random chance")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("VERITAS — Held-Out Test ROC Curve")
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(roc_path, dpi=150)
        plt.close()
        saved.append(str(roc_path))

        # Precision-Recall curve (both frame-level and video-level)
        pr_path = figures_dir / "pr_curve.png"
        f_prec, f_rec, _ = precision_recall_curve(frame_y_true, frame_y_prob)
        f_ap = average_precision_score(frame_y_true, frame_y_prob)
        v_prec, v_rec, _ = precision_recall_curve(video_y_true, video_y_prob)
        v_ap = average_precision_score(video_y_true, video_y_prob)

        plt.figure(figsize=(6.5, 5))
        plt.plot(f_rec, f_prec, label=f"Frame-level (AP = {f_ap:.3f})", linewidth=2)
        plt.plot(v_rec, v_prec, label=f"Video-level mean (AP = {v_ap:.3f})", linewidth=2)
        plt.xlabel("Recall (FAKE)")
        plt.ylabel("Precision (FAKE)")
        plt.title("VERITAS — Held-Out Test Precision-Recall Curve")
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(pr_path, dpi=150)
        plt.close()
        saved.append(str(pr_path))

    # Video-level mean probability distribution for REAL vs FAKE
    dist_path = figures_dir / "video_prob_distribution.png"
    real_probs = video_y_prob[video_y_true == 0]
    fake_probs = video_y_prob[video_y_true == 1]

    plt.figure(figsize=(7, 4.8))
    plt.hist(real_probs, bins=12, alpha=0.65, label=f"REAL videos (n={len(real_probs)})", color="steelblue")
    plt.hist(fake_probs, bins=12, alpha=0.65, label=f"FAKE videos (n={len(fake_probs)})", color="indianred")
    plt.axvline(DEFAULT_THRESHOLD, color="black", linestyle="--", linewidth=1.5, label="Threshold = 0.50")
    plt.xlabel("Mean Predicted FAKE Probability")
    plt.ylabel("Number of Videos")
    plt.title("VERITAS — Test Video Probability Distribution")
    plt.xlim(0.0, 1.0)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(dist_path, dpi=150)
    plt.close()
    saved.append(str(dist_path))

    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VERITAS MobileNetV2 on held-out test set.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    from tensorflow import keras

    if not args.model_path.is_file():
        print(f"[ERROR] Model checkpoint not found: {args.model_path}")
        return 1

    print("[STEP 1] Loading and verifying held-out test manifest ONLY...", flush=True)
    test_rows, manifest_summary = load_test_manifest_only(args.manifest, verify_paths=True)
    print(f"  Test frames: {manifest_summary['test_frames']} "
          f"(REAL={manifest_summary['test_real_frames']}, FAKE={manifest_summary['test_fake_frames']})", flush=True)
    print(f"  Unique test videos: {manifest_summary['unique_test_videos']} | "
          f"groups: {manifest_summary['unique_test_groups']}", flush=True)
    print(f"  Train/val rows excluded: {manifest_summary['train_val_rows_excluded']}", flush=True)

    print(f"[STEP 2] Loading saved model checkpoint: {args.model_path}", flush=True)
    model = keras.models.load_model(str(args.model_path))
    print(f"  Model name: {model.name} | input_shape={model.input_shape} | output_shape={model.output_shape}", flush=True)

    test_ds = build_tf_dataset(
        test_rows,
        batch_size=args.batch_size,
        image_size=MODEL_IMAGE_SIZE,
        augment=False,
        shuffle=False,
    )

    print("[STEP 3] Running inference on held-out test frames...", flush=True)
    probs = model.predict(test_ds, verbose=0).ravel()
    y_true = np.asarray([int(r["label_id"]) for r in test_rows], dtype=np.int32)

    frame_predictions: list[dict[str, Any]] = []
    for row, prob in zip(test_rows, probs):
        p = float(prob)
        pred_id = 1 if p >= args.threshold else 0
        frame_predictions.append(
            {
                "image_path": row["image_path"],
                "video_filename": row["video_filename"],
                "group_id": row["group_id"],
                "actual_label_id": int(row["label_id"]),
                "actual_label": row["label"],
                "predicted_probability": round(p, 6),
                "predicted_label_id": pred_id,
                "predicted_label": "FAKE" if pred_id == 1 else "REAL",
            }
        )

    frame_metrics = compute_binary_metrics(y_true, probs, threshold=args.threshold, level="frame")
    frame_metrics["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
    frame_metrics["model_path"] = str(args.model_path)
    frame_metrics["manifest_summary"] = manifest_summary

    print("[STEP 4] Aggregating to video-level predictions (mean probability, thr=0.5)...", flush=True)
    video_rows = aggregate_video_predictions(frame_predictions, threshold=args.threshold)
    video_y_true = np.asarray([r["actual_label_id"] for r in video_rows], dtype=np.int32)
    video_y_prob = np.asarray([r["mean_fake_probability"] for r in video_rows], dtype=np.float64)

    video_metrics = compute_binary_metrics(
        video_y_true, video_y_prob, threshold=args.threshold, level="video"
    )
    video_metrics["evaluated_at_utc"] = frame_metrics["evaluated_at_utc"]
    video_metrics["aggregation_rule"] = "mean_fake_probability >= 0.5 -> FAKE (1)"
    video_metrics["unique_videos"] = len(video_rows)
    video_metrics["video_predictions"] = video_rows

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    preds_csv = args.reports_dir / "test_predictions.csv"
    with preds_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(frame_predictions[0].keys()))
        writer.writeheader()
        writer.writerows(frame_predictions)

    (args.reports_dir / "test_metrics.json").write_text(
        json.dumps(frame_metrics, indent=2), encoding="utf-8"
    )
    (args.reports_dir / "video_level_metrics.json").write_text(
        json.dumps(video_metrics, indent=2), encoding="utf-8"
    )

    plot_paths = save_evaluation_plots(
        frame_y_true=y_true,
        frame_y_prob=probs,
        frame_cm=np.asarray(frame_metrics["confusion_matrix"]["matrix"]),
        video_y_true=video_y_true,
        video_y_prob=video_y_prob,
        video_cm=np.asarray(video_metrics["confusion_matrix"]["matrix"]),
        figures_dir=args.figures_dir,
    )

    print("\n=== HELD-OUT TEST RESULTS ===")
    print(f"Frame-level ({frame_metrics['samples']} frames): "
          f"Acc={frame_metrics['accuracy']:.4f} Prec={frame_metrics['precision']:.4f} "
          f"Rec={frame_metrics['recall']:.4f} F1={frame_metrics['f1_score']:.4f} "
          f"AUC={frame_metrics['roc_auc']}")
    print(f"  CM: {frame_metrics['confusion_matrix']['matrix']}")
    print(f"Video-level ({video_metrics['samples']} videos): "
          f"Acc={video_metrics['accuracy']:.4f} Prec={video_metrics['precision']:.4f} "
          f"Rec={video_metrics['recall']:.4f} F1={video_metrics['f1_score']:.4f} "
          f"AUC={video_metrics['roc_auc']}")
    print(f"  CM: {video_metrics['confusion_matrix']['matrix']}")
    print("Plots saved:", plot_paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
