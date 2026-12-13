"""
VERITAS — Streamlit Upload Interface (Validation & Resource Protection Phase).

NOTE: Deepfake detection inference is NOT active yet. This interface validates
uploaded MP4 videos safely using `src.inference.upload_validator` and displays
clear feedback without exposing local filesystem paths or making fake predictions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_upload_limits
from src.inference.upload_validator import (
    temporary_uploaded_video,
    validate_video_path,
)

limits = get_upload_limits()

st.set_page_config(
    page_title="VERITAS — Video Upload Validation",
    layout="centered",
)

st.title("VERITAS — Deepfake Video Detection")
st.caption(
    "A Hybrid Fuzzy-Rule-Based Model for Detecting AI-Generated Deepfake Videos "
    "in Social Media."
)

st.subheader("Upload a Video")

# Show clear resource limits upfront.
col1, col2, col3, col4 = st.columns(4)
col1.metric("Max Size", f"{limits.max_file_size_mb} MB")
col2.metric("Max Duration", f"{int(limits.max_duration_seconds // 60)} min")
col3.metric("Max Resolution", "1080p")
col4.metric("Format", "MP4")

st.info(
    f"To stay fast and lightweight, VERITAS analyses **{limits.default_sample_frames} "
    "evenly spaced sampled frames** per video (resized to "
    f"{limits.model_image_size[0]}×{limits.model_image_size[1]}), not every frame."
)

uploaded_file = st.file_uploader(
    "Choose an MP4 video file",
    type=[ext.lstrip(".") for ext in limits.allowed_extensions],
    help=(
        f"Accepted: MP4 only, up to {limits.max_file_size_mb} MB, "
        f"{int(limits.max_duration_seconds // 60)} minutes, and 1080p "
        f"({limits.max_width}×{limits.max_height})."
    ),
)

if uploaded_file is not None:
    reported_size = getattr(uploaded_file, "size", None)
    with st.spinner("Validating video integrity and limits..."):
        with temporary_uploaded_video(
            uploaded_file,
            filename=uploaded_file.name,
            reported_size=reported_size,
            limits=limits,
        ) as (tmp_path, precheck_error):
            if precheck_error is not None:
                result = precheck_error
            elif tmp_path is None:
                result = None
            else:
                result = validate_video_path(
                    tmp_path,
                    original_filename=uploaded_file.name,
                    limits=limits,
                    sample_frames=limits.default_sample_frames,
                )

    if result is None or not result.is_valid:
        reason = (
            result.message
            if result is not None
            else "The uploaded video could not be validated."
        )
        st.error(f"**Upload rejected:** {reason}")
    else:
        meta = result.metadata
        st.success("**Upload accepted:** Video passed all integrity and resource checks.")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Duration", f"{meta['duration_seconds']:.1f} s")
        m2.metric("Resolution", f"{meta['width']}×{meta['height']}")
        m3.metric("FPS", f"{meta['fps']:.2f}")
        m4.metric("Sampled Frames", str(meta["sample_count"]))

        timestamps = ", ".join(f"{t:.2f}s" for t in meta.get("sample_timestamps", []))
        if timestamps:
            st.caption(f"Planned sample timestamps: {timestamps}")

        st.warning(
            "**Model training in progress.** Deepfake detection (REAL / FAKE) "
            "and fuzzy risk scoring are not active yet. No prediction has been made."
        )
