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

### Upload Restrictions & Validation Workflow (Streamlit)

All upload and resource-protection limits are defined centrally in `src/config.py` and enforced at both the Streamlit server layer (`.streamlit/config.toml`) and application layer (`src/inference/upload_validator.py`):

| Limit | Configured Value |
|---|---|
| Max file size | **200 MB** (`maxUploadSize = 200` + precheck + chunked stream abort) |
| Max duration | **300 seconds (5 minutes)** |
| Max resolution | **1920 × 1080** (1080p envelope; supports landscape & portrait) |
| Supported format | **MP4 only** (validated via OpenCV, not filename/MIME alone) |
| Sampled frames | **5 evenly spaced `224×224` RGB frames** (lazy generator, bounded) |

Validation workflow:
1. Extension and file size are checked **before** writing any bytes to disk.
2. Accepted uploads are streamed in 1 MiB chunks to a temporary `.mp4` file that is always deleted on exit (success, rejection, or error).
3. OpenCV opens and decodes the first frame and validates FPS, width, height, frame count, duration, and resolution.
4. Rejected files display a clear, path-free error message and are blocked from reaching frame extraction or inference.

Run the upload-validation interface locally:

```powershell
streamlit run app/streamlit_app.py
```

*(Deepfake prediction is intentionally not active yet; accepted videos display a "Model training in progress" notice.)*

### Run Tests

```powershell
python -m pytest -v
```

## 8. Current Development Status

**Upload Validation & Resource Protection: COMPLETE**

- [x] Phase 0: Environment inspected, project structure & documentation created.
- [x] Phase 1: `VERITAS\.venv` created, dependencies installed, DFDC sample dataset downloaded to `C:\VERITAS_DATA\raw\train_sample_videos`, integrity report saved (`reports/dataset_integrity.json`).
- [x] GitHub repository initialized and initial commit pushed (`main`).
- [x] Phase 2: All 400 videos rechecked (`397` usable: `76` REAL, `321` FAKE; `3` empty 0-byte videos recorded & excluded).
- [x] Phase 2: Leakage-free group-level splits created (`train`: 292 videos / 171 groups, `val`: 51 videos / 36 groups, `test`: 54 videos / 36 groups; `seed=42`).
- [x] Phase 2: `1,985` evenly spaced `224×224` RGB frames extracted (`0` failures) with verified zero video/group leakage (`reports/preprocessing_report.json`).
- [x] Upload Validation & Resource Protection: Central config (`src/config.py`), `.streamlit/config.toml`, validator + safe temp-file/bounded sampler (`src/inference/upload_validator.py`), Streamlit upload UI (`app/streamlit_app.py`), and automated tests (`tests/test_upload_validation.py`).
- [ ] Phase 3: MobileNetV2 transfer learning & evaluation.
- [ ] Phase 4: Fuzzy-rule-based risk scoring & full Streamlit inference integration.
