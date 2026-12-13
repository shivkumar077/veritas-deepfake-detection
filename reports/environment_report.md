# Environment Inspection Report — VERITAS

**Date:** 2026-12-12  
**Project Phase:** Phase 0 — Project Foundation and Dataset Readiness  
**Workspace:** `c:\Users\sk699\OneDrive\Desktop\DEEPFAKE`

## 1. Summary

| Component | Detected Value |
|---|---|
| Operating System | Microsoft Windows 11 Home Single Language (Version `10.0.26300`, 64-bit) |
| CPU | AMD Ryzen 7 5800HS with Radeon Graphics (8 cores / 16 logical processors) |
| RAM | ~15.40 GB total (~0.42 GB free at inspection time — close unused apps before heavy work) |
| Disk Space (`C:`) | 247.4 GB free / 704.76 GB used |
| Python | `3.12.6` (`C:\Users\sk699\AppData\Local\Programs\Python\Python312\python.exe`) |
| `py` Launcher | Available (`-V:3.12` default; only Python 3.12 registered) |
| `venv` Module | Available (`python -m venv`) |
| Conda | Not installed |
| Git | `2.45.1.windows.1` (`C:\Program Files\Git\cmd\git.exe`) |
| NVIDIA GPU | NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM, Driver `566.07`) |
| CUDA (Driver Report) | CUDA `12.7` supported by driver (`nvidia-smi`) |
| CUDA Toolkit (`nvcc`) | Not installed (`nvcc` not found, `CUDA_PATH` not set) |
| Existing Workspace Files | Workspace was empty prior to creating `VERITAS/` |

## 2. Python Environments & Pre-Installed Packages

- Only the system Python `3.12.6` environment was detected.
- `pip` version: `24.2`.
- No project virtual environment exists yet. Create one inside `VERITAS/.venv` to isolate dependencies from global packages (which include unrelated tools like `fastapi`, `Flask`, `PyQt5`, `SQLAlchemy`, and `pygame`).
- Notable **already installed** global packages (relevant to ML):
  - `numpy 2.2.2`
  - `matplotlib 3.10.0`
  - `pillow 11.1.0`
  - `pytest 9.2.0`
  - `ruff 0.17.3`
  - `requests 2.32.3`
- Notable **missing** project packages (to be installed in `.venv` via `requirements.txt`):
  - `tensorflow` (Keras is bundled with TensorFlow 2.16+ as `keras`)
  - `opencv-python`
  - `scikit-learn`
  - `pandas`
  - `seaborn`
  - `streamlit`
  - `tqdm`
  - `jupyter` / `ipykernel`

> **Note on NumPy compatibility:** Global Python has `numpy 2.2.2`, which is newer than what some TensorFlow 2.16–2.18 releases expect. Installing into an isolated `.venv` using the pinned bounds in `requirements.txt` avoids conflicts with other projects on this machine.

## 3. GPU & TensorFlow Compatibility Assessment

- The machine has a capable GPU (**NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM**) and a current driver (`566.07`).
- However, **native Windows TensorFlow GPU support ended after TensorFlow 2.10**, and TensorFlow 2.10 does **not** support Python 3.12.
- On **native Windows with Python 3.12**, installing `tensorflow` provides the **CPU-only** build. No CUDA Toolkit or `cuDNN` packages are needed or installed for CPU execution.
- Therefore, for Phase 0 and local development:
  - **`requirements.txt` targets CPU TensorFlow** on native Windows to avoid installing large, unusable GPU packages.
  - CPU training for MobileNetV2 transfer learning on a small DFDC sample dataset (frozen base layers, 224x224 frames) is practical for a beginner project.
  - **Optional GPU acceleration later:** If training takes too long on CPU, the developer can either:
    1. Use **WSL2 (Ubuntu)** with `tensorflow[and-cuda]` (uses the RTX 3050 directly), **or**
    2. Run `notebooks/03_model_training.ipynb` on **Google Colab** or **Kaggle Notebooks** with a free GPU.

## 4. Warnings & Recommendations

1. **Low free RAM at inspection time (~441 MB free of 15.4 GB):** Several background applications (e.g., Chrome, NVIDIA Broadcast) were running. Close heavy background apps before frame extraction or model training.
2. **OneDrive-synced workspace:** The project lives under `OneDrive\Desktop\DEEPFAKE\VERITAS`. Large video datasets (`data/raw/`) and extracted frames (`data/processed/`) can consume significant OneDrive quota and slow down sync. Consider excluding `data/raw/`, `data/processed/`, and `.venv/` from OneDrive sync, or pausing OneDrive during heavy preprocessing.
3. **Dataset access:** Kaggle account and DFDC dataset access are not yet set up. See [dataset_access_guide.md](dataset_access_guide.md).
4. **No packages were installed and no model was trained during Phase 0 environment inspection.**
