"""
VERITAS — Video Forensics & Deepfake Risk Assessment Application (Streamlit).

Connects:
  - Upload validation & resource protection (`src.inference.upload_validator`)
  - Automatic FFmpeg video normalization (`src.preprocessing.video_normalizer`)
  - MobileNetV2 frame-level inference & video aggregation (`src.inference.predictor`)
  - Mamdani fuzzy-rule-based risk scoring (`src.fuzzy.risk_engine`)

Experimental academic prototype (test ROC-AUC ~ 0.5835). Not production-ready.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_MODEL_PATH, UploadLimits, get_upload_limits
from src.inference.predictor import (
    VideoAnalysisResult,
    analyze_video_file,
    load_trained_model,
)
from src.inference.upload_validator import (
    ValidationResult,
    temporary_uploaded_video,
    validate_video_path,
)
from src.preprocessing.video_normalizer import (
    FFmpegUnavailableError,
    NormalizationResult,
    VideoNormalizationError,
    normalize_video,
)

# ---------------------------------------------------------------------------
# Pure helper functions (easily testable without running a Streamlit server)
# ---------------------------------------------------------------------------


def process_uploaded_video_with_normalization(
    uploaded_file: Any,
    model: Any | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    limits: UploadLimits | None = None,
    stage_callback: Callable[[int, str], None] | None = None,
) -> tuple[
    NormalizationResult | None,
    ValidationResult | None,
    VideoAnalysisResult | None,
    str | None,
]:
    """
    Full smart-upload pipeline:
      1. Upload received & streamed to unique temp dir.
      2. Video probed, validated, and normalized to H.264/yuv420p MP4.
      3. Normalized MP4 validated with OpenCV.
      4. Bounded 224x224 RGB frames extracted, MobileNetV2 inference & fuzzy risk run.

    Guarantees:
      - Rejected or failed uploads never reach inference.
      - Both original and normalized temp files are always deleted on exit.
      - Never exposes internal filesystem paths in error messages.
    """
    active_limits = limits or get_upload_limits()
    reported_size = getattr(uploaded_file, "size", None)
    filename = getattr(uploaded_file, "name", "upload.mp4")

    def _notify(stage: int, label: str) -> None:
        if stage_callback is not None:
            stage_callback(stage, label)

    _notify(1, "Upload received.")

    with temporary_uploaded_video(
        uploaded_file,
        filename=filename,
        reported_size=reported_size,
        limits=active_limits,
    ) as (tmp_path, precheck_error):
        if precheck_error is not None:
            return None, precheck_error, None, precheck_error.message
        if tmp_path is None:
            return None, None, None, "The uploaded video could not be staged for validation."

        _notify(2, "Video validated.")

        try:
            norm_result = normalize_video(
                input_path=tmp_path,
                output_dir=tmp_path.parent,
                limits=active_limits,
            )
        except (VideoNormalizationError, FFmpegUnavailableError) as exc:
            msg = getattr(exc, "message", str(exc))
            return None, None, None, msg
        except Exception as exc:  # noqa: BLE001
            return None, None, None, f"Video normalization failed ({type(exc).__name__})."

        _notify(3, "Video normalized.")

        val_result = validate_video_path(
            norm_result.normalized_path,
            original_filename="normalized.mp4",
            limits=active_limits,
            sample_frames=active_limits.default_sample_frames,
        )
        if not val_result.is_valid:
            return norm_result, val_result, None, val_result.message

        try:
            analysis = analyze_video_file(
                norm_result.normalized_path,
                original_filename=filename,
                model=model,
                model_path=model_path,
                limits=active_limits,
                sample_frames=active_limits.default_sample_frames,
                validation=val_result,
            )
            _notify(4, "Frames extracted.")
            _notify(5, "AI analysis completed.")
            _notify(6, "Fuzzy assessment completed.")
            return norm_result, val_result, analysis, None
        except FileNotFoundError:
            return (
                norm_result,
                val_result,
                None,
                "Trained model checkpoint is unavailable locally. "
                "Please train the model before running video analysis.",
            )
        except Exception as exc:  # noqa: BLE001
            return (
                norm_result,
                val_result,
                None,
                f"Video analysis could not be completed ({type(exc).__name__}).",
            )


def process_uploaded_video(
    uploaded_file: Any,
    model: Any | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    limits: UploadLimits | None = None,
) -> tuple[ValidationResult | None, VideoAnalysisResult | None, str | None]:
    """Backward-compatible wrapper returning `(validation, analysis, error)`."""
    _norm, val_res, analysis, err = process_uploaded_video_with_normalization(
        uploaded_file=uploaded_file,
        model=model,
        model_path=model_path,
        limits=limits,
    )
    return val_res, analysis, err


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

_CUSTOM_CSS = """
<style>
    .veritas-hero {
        padding: 1.25rem 1.5rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
        border: 1px solid #334155;
        margin-bottom: 1.25rem;
    }
    .veritas-hero h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .veritas-hero p {
        margin: 0.4rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.95rem;
    }
    .veritas-card {
        padding: 1rem 1.15rem;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        background-color: #f8fafc;
        margin-bottom: 0.75rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.04em;
    }
    .risk-LOW { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .risk-MODERATE { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
    .risk-HIGH { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
</style>
"""


@st.cache_resource(show_spinner=False)
def _get_cached_model(model_path_str: str) -> Any:
    return load_trained_model(Path(model_path_str))


def _render_app() -> None:
    limits = get_upload_limits()
    accepted_types = [ext.lstrip(".") for ext in limits.allowed_extensions]
    formats_display = ", ".join(t.upper() for t in accepted_types)

    st.set_page_config(
        page_title="VERITAS — Video Forensics Prototype",
        layout="centered",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="veritas-hero">
            <h1>VERITAS</h1>
            <p>Hybrid Fuzzy-Rule-Based Deepfake Video Assessment Prototype &middot; MobileNetV2 + Mamdani Fuzzy Logic</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_available = DEFAULT_MODEL_PATH.is_file()
    if not model_available:
        st.error(
            "Trained model checkpoint (`models/mobilenetv2_best.keras`) was not found locally. "
            "Upload validation and normalization still work, but AI inference is unavailable until the model is trained."
        )

    # 1. UPLOAD SECTION
    st.subheader("1. Upload Video")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Max Size", f"{limits.max_file_size_mb} MB")
    c2.metric("Max Duration", f"{int(limits.max_duration_seconds // 60)} min")
    c3.metric("Max Input", "4K (Normalized)")
    c4.metric("Formats", formats_display)

    st.caption(
        f"Accepted formats: **{formats_display}**. Incompatible containers, aspect ratios, "
        "and rotation metadata are automatically normalized to an H.264 MP4 before VERITAS "
        f"analyses **{limits.default_sample_frames} evenly spaced sampled frames** "
        f"({limits.model_image_size[0]}×{limits.model_image_size[1]} RGB), not every frame."
    )

    uploaded_file = st.file_uploader(
        "Select a video clip",
        type=accepted_types,
        help=(
            f"Accepted: {formats_display} · up to {limits.max_file_size_mb} MB · "
            f"{int(limits.max_duration_seconds // 60)} minutes."
        ),
    )

    if uploaded_file is not None:
        with st.expander("Uploaded Video Preview", expanded=False):
            try:
                st.video(uploaded_file)
            except Exception:  # noqa: BLE001
                st.caption("Preview unavailable for this container in browser; normalization will still run.")

        # 2. ANALYSIS STATUS
        st.subheader("2. Processing Pipeline")
        stage_box = st.status("Running VERITAS video pipeline...", expanded=True)
        stage_labels = {
            1: "1. Upload received",
            2: "2. Video validated",
            3: "3. Video normalized",
            4: "4. Frames extracted",
            5: "5. AI analysis completed",
            6: "6. Fuzzy assessment completed",
        }

        def _on_stage(stage_num: int, _msg: str) -> None:
            stage_box.write(f"✓ {stage_labels.get(stage_num, _msg)}")

        loaded_model = None
        if model_available:
            loaded_model = _get_cached_model(str(DEFAULT_MODEL_PATH))

        norm_result, val_result, analysis, err_msg = process_uploaded_video_with_normalization(
            uploaded_file,
            model=loaded_model,
            model_path=DEFAULT_MODEL_PATH,
            limits=limits,
            stage_callback=_on_stage,
        )

        if err_msg is not None or analysis is None:
            stage_box.update(label="Processing stopped", state="error", expanded=True)
            st.error(f"**Analysis stopped:** {err_msg or 'Unknown validation error.'}")
        else:
            stage_box.update(label="All 6 pipeline stages completed", state="complete", expanded=False)

            if norm_result is not None:
                st.markdown("#### Normalization & Input Summary")
                n1, n2, n3, n4 = st.columns(4)
                n1.metric("Original File", Path(uploaded_file.name).suffix.upper().lstrip(".") or "VIDEO")
                n2.metric(
                    "Original Resolution",
                    f"{norm_result.effective_width}×{norm_result.effective_height}",
                    delta=norm_result.original_orientation.capitalize(),
                    delta_color="off",
                )
                n3.metric(
                    "Normalized MP4",
                    f"{norm_result.normalized_width}×{norm_result.normalized_height}",
                    delta="H.264 / yuv420p",
                    delta_color="off",
                )
                n4.metric(
                    "Original Size / Dur",
                    f"{norm_result.original_size_bytes / (1024 * 1024):.1f} MB",
                    delta=f"{norm_result.duration_seconds:.1f} s",
                    delta_color="off",
                )
                st.caption(
                    f"Source filename: `{uploaded_file.name}` · "
                    f"Input codec: `{norm_result.codec_in}` · "
                    f"Rotation metadata: `{norm_result.rotation_degrees}°`"
                )

            # 3. RESULTS SECTION
            st.subheader("3. Assessment Results")
            meta = analysis.validation.metadata

            r1, r2, r3 = st.columns(3)
            r1.metric(
                "A. Model FAKE Probability",
                f"{analysis.mean_fake_probability * 100:.1f}%",
                help="Mean MobileNetV2 P(FAKE) across sampled frames.",
            )
            r2.metric(
                "B. Model Classification",
                analysis.model_classification,
                delta=f"Threshold {analysis.classification_threshold:.2f}",
                delta_color="off",
                help="REAL if mean P(FAKE) < 0.50, else FAKE.",
            )
            r3.metric(
                "C. Fuzzy Risk Score",
                f"{analysis.fuzzy_result.risk_score:.1f} / 100",
                delta=analysis.fuzzy_result.risk_category,
                delta_color="off",
                help="Experimental Mamdani fuzzy risk indicator (not a calibrated probability).",
            )

            badge_cls = f"risk-{analysis.fuzzy_result.risk_category}"
            st.markdown(
                f"""
                <div class="veritas-card">
                    <span class="risk-badge {badge_cls}">FUZZY RISK: {analysis.fuzzy_result.risk_category} ({analysis.fuzzy_result.risk_score:.1f}/100)</span>
                    <p style="margin-top: 0.6rem; margin-bottom: 0.25rem;"><strong>Summary:</strong> {analysis.summary_explanation}</p>
                    <p style="margin: 0; color: #475569; font-size: 0.9rem;">
                        <strong>Prediction Consistency:</strong> {analysis.fuzzy_result.consistency_score:.2f} / 1.00
                        (std = {analysis.std_fake_probability:.4f})
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### Video & Frame Statistics")
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("Frames Analysed", str(analysis.sampled_frames_count))
            s2.metric("Mean P(FAKE)", f"{analysis.mean_fake_probability:.3f}")
            s3.metric("Median P(FAKE)", f"{analysis.median_fake_probability:.3f}")
            s4.metric("Std Dev", f"{analysis.std_fake_probability:.3f}")
            s5.metric("Video Duration", f"{meta['duration_seconds']:.1f} s")

            df_frames = pd.DataFrame(
                [
                    {
                        "Frame #": fp.frame_index + 1,
                        "Timestamp (s)": fp.timestamp_seconds,
                        "P(FAKE)": fp.fake_probability,
                        "Frame Label (0.5)": "FAKE" if fp.fake_probability >= 0.5 else "REAL",
                    }
                    for fp in analysis.frame_results
                ]
            )
            st.bar_chart(df_frames.set_index("Timestamp (s)")["P(FAKE)"], height=200)
            st.dataframe(df_frames, use_container_width=True, hide_index=True)

            with st.expander("Fuzzy Rule Activations & Explanation"):
                st.write(analysis.fuzzy_result.explanation)
                if analysis.fuzzy_result.active_rules:
                    rules_df = pd.DataFrame(
                        [
                            {
                                "Rule": r.rule_id,
                                "Mean Prob": r.antecedent_prob,
                                "Consistency": r.antecedent_consistency,
                                "Risk Output": r.consequent_risk,
                                "Activation": r.strength,
                            }
                            for r in analysis.fuzzy_result.active_rules
                        ]
                    )
                    st.dataframe(rules_df, use_container_width=True, hide_index=True)

    # 4. LIMITATIONS & DISCLAIMER
    st.divider()
    st.subheader("Limitations & Responsible Use")
    st.warning(
        "**Experimental Academic Prototype — Not Production-Ready**\n\n"
        "- **Current benchmark:** Held-out DFDC test ROC-AUC is **0.5835** (video-level) / **0.5810** (frame-level).\n"
        "- **Automated assessment only:** Output is **not** definitive forensic proof.\n"
        "- **Expected errors:** Authentic (`REAL`) videos may be incorrectly flagged, and manipulated (`FAKE`) videos may be missed.\n"
        "- **Fuzzy risk score:** The `0–100` score is an experimental interpretability indicator combining mean score and frame agreement — **not** a calibrated probability."
    )


if __name__ == "__main__":
    _render_app()
