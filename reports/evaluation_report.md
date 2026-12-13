# VERITAS — Phase 3B Held-Out Evaluation Report

**Date:** 2026-12-13  
**Checkpoint Evaluated:** `models/mobilenetv2_best.keras` (best validation-loss checkpoint, epoch 1, frozen ImageNet MobileNetV2 base)  
**Test Split Independence:** Strictly preserved. Test data (`270` frames / `54` videos / `36` groups) was never loaded during training, checkpoint selection, or threshold selection. No model weights or thresholds were modified after evaluation.

## 1. Test Set Summary

| Metric | Value |
|---|---:|
| Test frames | `270` (`REAL`: `55` [20.4%], `FAKE`: `215` [79.6%]) |
| Unique test videos | `54` (`REAL`: `11` [20.4%], `FAKE`: `43` [79.6%]) |
| Unique source groups | `36` (`0` overlap with train/val) |
| Positive class / Threshold | `FAKE (1)` / `0.50` |

## 2. Results Summary (Validation vs. Held-Out Test)

| Metric | Validation (Frame, `n=255`) | Test (Frame, `n=270`) | Test (Video Mean, `n=54`) |
|---|---:|---:|---:|
| **Accuracy** | `0.6235` | `0.6556` | `0.6852` |
| **Precision (`FAKE`)** | `0.8333` | `0.8245` | `0.8250` |
| **Recall (`FAKE`)** | `0.6500` | `0.7209` | `0.7674` |
| **F1-Score (`FAKE`)** | `0.7303` | `0.7692` | `0.7952` |
| **ROC-AUC** | `0.6358` | `0.5810` | `0.5835` |

### Confusion Matrices (`REAL = 0`, `FAKE = 1`, threshold `0.50`)

- **Frame-level (`270` frames):** `[[22, 33], [60, 155]]` — `TN=22`, `FP=33`, `FN=60`, `TP=155` (`REAL` recall = `40.0%`)
- **Video-level (`54` videos):** `[[4, 7], [10, 33]]` — `TN=4`, `FP=7`, `FN=10`, `TP=33` (`REAL` recall = `36.4%`)

## 3. Honest Analysis

1. **Generalization:** The baseline achieves slightly higher accuracy/F1 on test (`0.656` frame, `0.685` video) than validation (`0.624`), **but its imbalance-resistant ROC-AUC drops from `0.636` (val) to `0.581` (test frame) / `0.584` (test video)** — only modestly above random chance (`0.50`). It is **not** production-ready.
2. **Frame-level vs. Video-level:** Aggregating 5 frames per video via mean probability improved accuracy (`+2.96%`), recall (`+4.65%`), and F1 (`+2.60%`) by smoothing out single-frame noise.
3. **Class Imbalance Impact:** Because `79.6%` of test samples are `FAKE`, high `FAKE` precision (`~0.825`) and moderate accuracy (`~0.685`) must be interpreted alongside `ROC-AUC` (`~0.584`) and low `REAL` specificity (`4/11 = 36.4%`). A naive "always predict FAKE" classifier would score `79.6%` accuracy here.
4. **False Positives & False Negatives:**
   - **False Positives (`33` frames / `7` videos):** Authentic `REAL` clips misclassified as `FAKE`, likely due to background/lighting cues rather than genuine manipulation artifacts.
   - **False Negatives (`60` frames / `10` videos):** Subtle manipulated clips missed because shrinking full `1920×1080` frames down to `224×224` blurs fine facial boundaries.
5. **Baseline Limitations:** Full-frame resizing loses face detail, only `1,281` classification-head weights were trained, and the DFDC sample contains only `397` usable videos (`76` REAL, `321` FAKE).

## 4. Read-Only Face-Detection Feasibility Check (Train/Val Only)

- **Installed detector:** OpenCV (`cv2`) built-in `haarcascade_frontalface_default.xml`.
- **Not installed:** `mediapipe`, `mtcnn`, `facenet_pytorch`, `dlib`.
- **Result on 40 sampled `train/val` `224×224` full frames (test never touched):** `10/40` (**`25.0%`**) detected in `1.21 s` (`30.2 ms/frame`).
- **Interpretation:** Detection is low on already-downscaled `224×224` full frames because faces become very small. A separate future improvement milestone (using **train/val only**) should run face detection **on the original `1080p` video frames before resizing to `224×224`** (with fallback to center crop if no face is found) and consider selective fine-tuning of upper MobileNetV2 layers.
- **Estimated cost:** ~15–25 minutes for re-extracting face crops across 343 train/val videos on CPU (or installing `mediapipe` for much higher detection rate); ~5–10 minutes for optional light fine-tuning on CPU.
