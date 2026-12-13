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

### Run Leakage-Free Split & Frame Extraction (once dataset is extracted)

```powershell
# Splits only (no frames extracted yet)
python -m src.data.pipeline --raw-dir data/raw --output-dir data/processed

# Splits + 224x224 frame extraction (10 frames per video)
python -m src.data.pipeline --raw-dir data/raw --output-dir data/processed --extract-frames --frames-per-video 10
```

### Run Tests

```powershell
python -m pytest -v
```

## 8. Current Development Status

**Phase 0 — Project Foundation & Dataset Readiness: COMPLETE (pending dataset download)**

- [x] Environment inspected and documented (`reports/environment_report.md`).
- [x] Clean project structure created (`VERITAS/`).
- [x] `requirements.txt` prepared for Windows 11 / Python 3.12 (CPU TensorFlow).
- [x] Dataset access guide written (`reports/dataset_access_guide.md`).
- [x] Modular metadata parser, leakage-free splitter, frame extractor, pipeline CLI, and dataset validator implemented.
- [x] Starter notebooks created (outlines only).
- [x] Unit tests for Phase 0 pipeline logic created and passing.
- [ ] Kaggle account created & DFDC sample dataset downloaded to `data/raw/`.
- [ ] Dependencies installed inside `.venv`.
- [ ] Phase 1: EDA & Frame Extraction.
- [ ] Phase 2: MobileNetV2 Transfer Learning & Evaluation.
- [ ] Phase 3: Fuzzy-Rule-Based Risk Scoring & Streamlit App.
