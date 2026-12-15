# VERITAS

**A Hybrid Fuzzy-Rule-Based Model for Detecting AI-Generated Deepfake Videos in Social Media**

## 1. Project Overview

**VERITAS** is a college-level Machine Learning project designed to be clear, modular, reproducible, and easy to explain during an academic viva. It combines a deep-learning visual classifier (**MobileNetV2** via transfer learning) with an interpretable **fuzzy-rule-based risk scoring** module to estimate whether a short video clip is **REAL** or **FAKE** (AI-manipulated).

## 2. Problem Statement

AI-generated deepfake videos are increasingly shared on social media, spreading misinformation and eroding trust in digital media. A standalone binary probability from a CNN can be difficult for non-technical users to interpret when frame predictions fluctuate. VERITAS aims to:

1. Analyze sampled video frames using a lightweight pretrained CNN (**MobileNetV2**).
2. Aggregate frame-level evidence while preventing video-level data leakage during training and evaluation.
3. Translate model confidence and frame-level consistency into a human-readable **fuzzy risk score** (Low / Medium / High Risk).

## 3. Planned Architecture

```text
Input MP4 Video
      │
      ▼
Video Validation & Frame Extraction (OpenCV, 224×224)
      │
      ▼
MobileNetV2 (ImageNet pretrained backbone, frozen base)
      + Binary Classification Head (GlobalAvgPool → Dropout → Dense(1, sigmoid))
      │
      ▼
Frame-Level Fake Probabilities (REAL = 0, FAKE = 1)
      │
      ▼
Fuzzy-Rule-Based Risk Scoring Component
  (e.g., mean probability + frame variance / consistency → Risk Level)
      │
      ▼
Evaluation Reports & Streamlit Web App (planned in later phases)
```

## 4. Technology Stack

- **Language:** Python 3.12
- **Computer Vision:** OpenCV (`opencv-python`)
- **Deep Learning:** TensorFlow / Keras (MobileNetV2 transfer learning, ImageNet weights)
- **Data & Classical ML:** NumPy, Pandas, SciPy, Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Interpretability Layer:** Fuzzy-rule-based risk scoring module (`src/fuzzy/`)
- **Planned UI:** Streamlit (`app/`)
- **Testing:** `pytest`

## 5. Project Structure

```text
VERITAS/
├── data/
│   ├── raw/            # Downloaded DFDC sample archive & extracted videos + metadata.json
│   ├── processed/      # Leakage-free video splits, CSV manifests & extracted 224x224 frames
│   └── samples/        # Small demo clips (later phases)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
├── models/             # Saved trained models (git-ignored)
├── src/
│   ├── data/           # DFDC metadata parser, leakage-free splitter, pipeline & validator
│   ├── preprocessing/  # OpenCV video validator & 224x224 frame extractor
│   ├── training/       # MobileNetV2 training code (planned — not yet implemented)
│   ├── evaluation/     # Metrics, plots & ROC/confusion matrix (planned)
│   ├── fuzzy/          # Fuzzy-rule-based risk scoring module (planned)
│   └── inference/      # Single-video prediction pipeline (planned)
├── reports/
│   ├── environment_report.md
│   ├── dataset_access_guide.md
│   └── figures/
├── app/                # Streamlit UI (planned)
├── tests/              # Unit tests for metadata, splitting & frame sampling
├── README.md
├── requirements.txt
└── .gitignore
```

## 6. Dataset Requirements & Leakage Prevention

- **Primary Dataset:** Deepfake Detection Challenge (**DFDC**) sample dataset (`train_sample_videos.zip` with `metadata.json`).
- **Access Status:** Not yet downloaded. Follow [reports/dataset_access_guide.md](reports/dataset_access_guide.md) to set up Kaggle access safely.
- **Anti-Leakage Design:**
  - Data is split at the **video / source-group level**, never the individual frame level.
  - Each `REAL` original video and all of its manipulated `FAKE` variants (`original` field in `metadata.json`) share a `group_id` and stay in the same partition (`train`, `val`, or `test`).
  - `src/data/splits.py` automatically asserts zero overlap across splits via `verify_no_leakage()`.

## 7. Installation Instructions (Windows 11, CPU TensorFlow)

See [reports/environment_report.md](reports/environment_report.md) for full hardware details and why native Windows Python 3.12 uses the CPU build of TensorFlow.

```powershell
cd VERITAS

# 1. Create an isolated virtual environment
python -m venv .venv

# 2. Activate the virtual environment
.venv\Scripts\activate

# 3. Upgrade pip and install compatible dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Validate Dataset Readiness

```powershell
python -m src.data.validate_dataset
```

### Run Phase 2 Preprocessing (Integrity Check, Leakage-Free Splits & Frame Extraction)

The DFDC sample dataset is stored outside OneDrive and Git at `C:\VERITAS_DATA\raw\train_sample_videos`.

```powershell
python -m src.data.prepare_phase2
```

This workflow:
1. Rechecks all 400 `metadata.json` entries for file existence, size, and OpenCV decodability (excluding unreadable files and recording them without relabeling).
2. Creates reproducible, group-aware, stratified 70/15/15 video-level splits (`seed=42`) saved to `data/processed/video_splits.csv` and `data/processed/split_summary.json`.
3. Extracts **5 evenly spaced `224×224` RGB JPEG frames** per usable video under `data/processed/frames/<split>/<label>/` and records full traceability in `data/processed/frames_metadata.csv`.
4. Verifies zero video or group leakage across both the video splits and the frame manifest.
5. Writes a complete summary to `reports/preprocessing_report.json`.

> **Safety:** Re-running refuses to silently overwrite existing manifests unless `--force` is passed.

### Upload Restrictions & Automatic Video Normalization (Phase 5)

All upload, normalization, and resource-protection limits are defined centrally in `src/config.py` and enforced across `.streamlit/config.toml`, `src/inference/upload_validator.py`, and `src/preprocessing/video_normalizer.py`:

| Setting | Configured Value |
|---|---|
| Supported upload formats | **MP4, MOV, AVI, MKV, WEBM** (validated via FFmpeg stream probe, not extension alone) |
| Max upload size | **200 MB** (`maxUploadSize = 200` + precheck + chunked stream abort) |
| Max video duration | **300 seconds (5 minutes)** |
| Max input decoded resolution | **4096 × 4096** (decompression bomb guard; supports 4K inputs) |
| Normalized output bounds | H.264 (`libx264`) + `yuv420p` MP4, max long edge **1280 px**, max bitrate `4M`, timeout `120 s` |
| Sampled frames for AI | **5 evenly spaced `224×224` RGB frames** (bounded generator) |

**How Automatic Normalization Works:**
1. **No manual FFmpeg install required:** `imageio-ffmpeg` (included in `requirements.txt`) bundles a self-contained FFmpeg executable invoked strictly via argument arrays (`shell=False`).
2. **Orientation & aspect ratio:** Rotation metadata is corrected automatically, and landscape, portrait, and square aspect ratios are preserved without stretching faces.
3. **No upscaling:** Low-resolution footage (e.g., `640×480` or `720p`) keeps its original resolution; >1280px inputs (e.g., 4K) are safely downscaled.
4. **Full pipeline:** `Upload → Precheck → FFmpeg Probe & Normalize → OpenCV Validate → 5-Frame 224×224 RGB Extract → MobileNetV2 Inference → Video Aggregation → Mamdani Fuzzy Risk`. Both original and normalized temporary files are deleted automatically after processing or failure.

**Troubleshooting:**
- *"No decodable video stream was found"*: The uploaded file is corrupted, empty, or uses an unsupported/malformed codec. Re-export as standard H.264 MP4 and retry.
- *"Video normalization timed out"*: The video is too complex/long for CPU transcoding within `120 s`; trim the clip or upload a shorter segment.
- *"Trained model checkpoint not found"*: Run `python -m src.training.train` locally to generate `models/mobilenetv2_best.keras`.

### Phase 3A — MobileNetV2 Transfer Learning (Frozen Base, CPU)

Training uses **only** the `train` and `val` partitions from `data/processed/frames_metadata.csv`. The held-out `test` split (`270` frames) is never loaded or used during training.

- **Backbone:** `MobileNetV2` (`weights="imagenet"`, frozen: `2,257,984` non-trainable params)
- **Head:** `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(1, sigmoid)` (`1,281` trainable params; total `2,259,265`)
- **Input & preprocessing:** `224×224×3` RGB with embedded `mobilenet_v2.preprocess_input` (`[0, 255]` → `[-1, 1]`)
- **Label mapping:** `REAL = 0`, `FAKE = 1` (positive class; sigmoid output = `P(FAKE)`, default threshold `0.5`)
- **Observed manifest counts:** `train`: `1,460` (`270` REAL, `1,190` FAKE) | `val`: `255` (`55` REAL, `200` FAKE) | `test` excluded: `270`
- **Class weights (train only, balanced):** `{0 (REAL): 2.703704, 1 (FAKE): 0.613445}`
- **Configuration:** `batch_size=8` (chosen for ~0.73 GB free RAM on CPU), max `10` epochs, `Adam(lr=1e-4)`, `BinaryCrossentropy`, `EarlyStopping(patience=3)`, `ReduceLROnPlateau(factor=0.5, patience=2)`, `ModelCheckpoint(val_loss)`, `seed=42`
- **Training-only augmentation:** horizontal flip, small rotation (`0.04`), mild brightness (`±12/255`) and contrast (`0.9–1.1`); validation is **never** augmented.
- **Hardware note:** Native Windows TensorFlow `2.19.1` runs on **CPU only** (`RTX 3050` is not used natively on Windows Python 3.12). Training finished in `197.1 s` (stopped at epoch `4/10`, restored best epoch `1`).

**Validation Results (best checkpoint, epoch 1, threshold = `0.5` — NOT final test performance):**

| Metric | Value |
|---|---:|
| Validation Loss | `0.6632` |
| Accuracy | `0.6235` |
| Precision (`FAKE`) | `0.8333` |
| Recall (`FAKE`) | `0.6500` |
| F1-Score (`FAKE`) | `0.7303` |
| ROC-AUC (sklearn) | `0.6358` |

Run training:

```powershell
python -m src.training.train --batch-size 8 --epochs 10 --learning-rate 0.0001 --seed 42
```

### Phase 3B — Held-Out Test Evaluation (Frame & Video Level)

The best validation checkpoint (`models/mobilenetv2_best.keras`, epoch `1`) was evaluated **once** on the held-out `test` split (`270` frames / `54` videos / `36` groups, `0` overlap with train/val). Threshold remained fixed at `0.50` (`FAKE = 1` positive class).

| Metric | Validation (Frame, `n=255`) | Test (Frame, `n=270`) | Test (Video Mean, `n=54`) |
|---|---:|---:|---:|
| Accuracy | `0.6235` | `0.6556` | `0.6852` |
| Precision (`FAKE`) | `0.8333` | `0.8245` | `0.8250` |
| Recall (`FAKE`) | `0.6500` | `0.7209` | `0.7674` |
| F1-Score (`FAKE`) | `0.7303` | `0.7692` | `0.7952` |
| ROC-AUC | `0.6358` | `0.5810` | `0.5835` |

- **Frame-level CM:** `[[22, 33], [60, 155]]` | **Video-level CM:** `[[4, 7], [10, 33]]`
- **Limitations:** Because the test split is `79.6%` `FAKE`, `ROC-AUC` (`0.581` frame / `0.584` video) is the most informative ranking metric — modestly above random chance (`0.50`) and **not** production-ready. Full-frame `224×224` resizing shrinks subtle facial manipulation cues; face cropping on original 1080p frames before resizing is recommended as a future experiment using train/val only.
- See full analysis: [reports/evaluation_report.md](reports/evaluation_report.md).

Run evaluation:

```powershell
python -m src.evaluation.evaluate
```

### Phase 4 — Fuzzy-Rule-Based Risk Scoring & Complete Streamlit App

The Streamlit forensics interface connects upload validation, bounded frame sampling, MobileNetV2 inference, video-level aggregation, and Mamdani fuzzy risk scoring (`src/fuzzy/risk_engine.py`, `src/inference/predictor.py`, `app/streamlit_app.py`).

#### Fuzzy Logic Methodology & 9-Rule Table

1. **Inputs:**
   - **Mean FAKE Probability** $\bar{p} \in [0, 1]$ across sampled frames (`Low`, `Medium`, `High` membership functions).
   - **Prediction Consistency** $c = \text{clip}(1 - \sigma / 0.5, 0, 1) \in [0, 1]$, where $\sigma$ is the frame probability standard deviation (`Low`, `Medium`, `High` membership functions).
2. **Mamdani Inference & Centroid Defuzzification:** Rules combine `min(prob_mu, consistency_mu)`, clip output fuzzy sets (`Low`, `Moderate`, `High` over `[0, 100]`), aggregate with `max`, and defuzzify via centroid into a **Risk Score (0–100)** and category (`LOW < 35`, `MODERATE 35–65`, `HIGH >= 65`).

| Rule | Mean FAKE Prob | Consistency | Risk Output | Interpretation |
|---|---|---|---|---|
| `R1` | Low | High | **Low** | Consistent low fake signal |
| `R2` | Low | Medium | **Low** | Mostly low fake signal |
| `R3` | Low | Low | **Moderate** | Low mean, but strong disagreement lowers confidence |
| `R4` | Medium | High | **Moderate** | Consistent borderline signal |
| `R5` | Medium | Medium | **Moderate** | Borderline signal with moderate variance |
| `R6` | Medium | Low | **Moderate** | Uncertain borderline signal |
| `R7` | High | High | **High** | Consistent strong fake signal |
| `R8` | High | Medium | **High** | Strong fake signal with moderate variance |
| `R9` | High | Low | **Moderate** | High mean, but strong disagreement tempers risk |

> **Important:** The fuzzy risk score is an experimental interpretability indicator — **not** a calibrated probability or forensic certainty measure.

#### Running the Complete Application (One-Command Unified Launch — Phase 8)

**Prerequisites:**
- Python virtual environment (`VERITAS\.venv`) with `pip install -r requirements.txt`
- Node.js & npm with `cd frontend; npm install`
- Trained model checkpoint placed locally at `models/mobilenetv2_best.keras` (**never committed to Git**; generate via `python -m src.training.train`)

**Start VERITAS with one command** (from `VERITAS/`):

```powershell
.\start-veritas.ps1
```

This unified launcher:
1. Verifies `.venv`, `frontend/node_modules`, and `models/mobilenetv2_best.keras`.
2. Starts the FastAPI backend on `http://127.0.0.1:8000` (`/api/health`).
3. Starts the React + Vite frontend on **http://localhost:5173** (with `/api/*` proxied to FastAPI).
4. Waits for both services to pass health checks and opens **http://localhost:5173** in your browser.
5. Press **`Ctrl+C`** in the terminal to stop both services cleanly.

**Troubleshooting:**
- *Port 8000 or 5173 already in use:* `start-veritas.ps1` reuses a healthy VERITAS instance or exits safely without killing unrelated apps. Close the conflicting process and retry.
- *Missing model weights:* Place `mobilenetv2_best.keras` in `VERITAS/models/` or pass `-AllowMissingModel` to inspect the UI without inference.

#### Fallback: Streamlit Application

```powershell
streamlit run app/streamlit_app.py
```

#### Known Limitations & Future Improvements
- **Experimental academic prototype:** Held-out DFDC test `ROC-AUC` is `0.5835` (video) / `0.5810` (frame). Real videos may be flagged and deepfakes may be missed.
- **Full-frame resizing:** Downscaling `1920×1080` frames to `224×224` blurs subtle facial artifacts.
- **Future improvements:** Face-focused cropping on original `1080p` frames before resizing, selective fine-tuning of upper MobileNetV2 layers (using train/val only), and training on larger multi-source datasets.

### Run Tests

```powershell
python -m pytest -v
```

## 8. Current Development Status

**Phase 4 — Fuzzy-Rule-Based Risk Scoring & Complete Streamlit Integration: COMPLETE**

- [x] Phase 0: Environment inspected, project structure & documentation created.
- [x] Phase 1: `VERITAS\.venv` created, dependencies installed, DFDC sample dataset downloaded to `C:\VERITAS_DATA\raw\train_sample_videos`, integrity report saved (`reports/dataset_integrity.json`).
- [x] Phase 2: All 400 videos rechecked (`397` usable: `76` REAL, `321` FAKE; `3` empty 0-byte videos recorded & excluded), leakage-free splits created, `1,985` `224×224` RGB frames extracted (`reports/preprocessing_report.json`).
- [x] Upload Validation & Resource Protection: Central config (`src/config.py`), `.streamlit/config.toml`, validator + safe temp-file/bounded sampler (`src/inference/upload_validator.py`).
- [x] Phase 3A: Frozen-base MobileNetV2 baseline trained on CPU (`models/mobilenetv2_best.keras`, local/git-ignored).
- [x] Phase 3B: Held-out frame-level & video-level evaluation completed (`reports/test_metrics.json`, `reports/video_level_metrics.json`, `reports/evaluation_report.md`).
- [x] Phase 4: Mamdani fuzzy risk engine (`src/fuzzy/risk_engine.py`), video-level inference service (`src/inference/predictor.py`), and Streamlit forensics app (`app/streamlit_app.py`).
- [x] Phase 5: Automatic FFmpeg video normalization (`src/preprocessing/video_normalizer.py`) supporting MP4, MOV, AVI, MKV, and WEBM.
- [x] Phase 7: FastAPI backend (`src/api/main.py`) and cinematic React + TypeScript + GSAP + Framer Motion frontend (`frontend/`) with Dark/Light editorial themes.
