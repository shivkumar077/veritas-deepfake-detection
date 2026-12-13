# DFDC Sample Dataset Access Guide — VERITAS

> **Status:** Dataset access has **not** been established yet. The developer does not currently have a Kaggle account. No dataset files have been downloaded or invented.

> [!CAUTION]
> **Security Rule:** Never paste your Kaggle password, API token, or `kaggle.json` contents into chat, source code, or Git commits. `kaggle.json` is already ignored in `.gitignore`.

## 1. Create a Kaggle Account

1. Open [https://www.kaggle.com/](https://www.kaggle.com/) in your browser.
2. Click **Register** (top right) and create a free account using your email or Google account.
3. Verify your email address and phone number if Kaggle asks (phone verification is often required to join competitions and download datasets).

## 2. Locate the DFDC Sample Dataset

1. While signed in to Kaggle, go to the official **Deepfake Detection Challenge** competition page:  
   [https://www.kaggle.com/competitions/deepfake-detection-challenge/data](https://www.kaggle.com/competitions/deepfake-detection-challenge/data)
2. Under the **Data** tab, look for the sample training archive (`train_sample_videos.zip`), which contains:
   - ~400 `.mp4` video clips (REAL and FAKE)
   - `metadata.json` (labels, split info, and `original` source video links)

> **Note:** Competition terms and file availability can change. Check the exact filename shown under the Kaggle **Data** tab before downloading.

## 3. Accept Applicable Competition Rules

1. On the competition page, click **Join Competition** or **I Understand and Accept** on the Rules page.
2. Read the license and academic-use terms carefully before accepting.
3. Once accepted, download buttons and Kaggle API access are unlocked for your account.

## 4. Download the Dataset (Manual Option — Recommended for Beginners)

1. Under the **Data** tab, download `train_sample_videos.zip` using your browser.
2. Move the downloaded `.zip` archive into:
   ```text
   VERITAS/data/raw/
   ```
3. Extract the archive inside `VERITAS/data/raw/` so that `metadata.json` and the `.mp4` files are accessible under `data/raw/` (either directly or inside a single subfolder such as `data/raw/train_sample_videos/`).
   - Tip: Our validation script automatically searches `data/raw/` recursively for `metadata.json`.

Expected layout after extraction:

```text
VERITAS/data/raw/
├── metadata.json
├── aagfhgtpmv.mp4
├── aakfkmkvwf.mp4
└── ... (remaining DFDC sample MP4 files)
```

## 5. Optional: Configure the Kaggle API (CLI Download)

If you prefer downloading from the terminal instead of a browser:

1. Install the Kaggle CLI inside your project virtual environment:
   ```powershell
   pip install kaggle
   ```
2. On Kaggle, go to **Account Settings** (`https://www.kaggle.com/settings`) → **API** → **Create New Token**.
3. Your browser will download a file named `kaggle.json`.
4. Place `kaggle.json` in your local user folder (outside this repository):
   ```text
   C:\Users\<YourUsername>\.kaggle\kaggle.json
   ```
5. Download the competition sample files into `data/raw/`:
   ```powershell
   kaggle competitions download -c deepfake-detection-challenge -f train_sample_videos.zip -p data/raw
   ```
   *(If `-f` is rejected by Kaggle for the current archive name, check the Data tab for the exact filename.)*
6. Extract the archive inside `data/raw/`:
   ```powershell
   Expand-Archive -Path data\raw\train_sample_videos.zip -DestinationPath data\raw\train_sample_videos
   ```

> **Reminder:** Never commit `kaggle.json` to Git and never share your token in chat or screenshots.

## 6. Verify the Dataset with VERITAS

Once extracted, run the validation script from the `VERITAS/` directory:

```powershell
python -m src.data.validate_dataset
```

To also verify that OpenCV can open and decode every MP4 file (after installing `requirements.txt`):

```powershell
python -m src.data.validate_dataset --check-readability
```

If the dataset is ready, the script will print the count of `REAL`, `FAKE`, missing, and usable videos.
