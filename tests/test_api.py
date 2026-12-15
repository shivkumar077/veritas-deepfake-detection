"""
Automated tests for the VERITAS FastAPI backend (`src/api/main.py`).

Uses FastAPI's TestClient with synthetic FFmpeg videos and a lightweight mock
model — no internet access or DFDC dataset required.
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import _inference_lock, _registry, create_app
from src.preprocessing.video_normalizer import get_ffmpeg_executable


def _make_synthetic_mov(path: Path) -> bytes:
    exe = get_ffmpeg_executable()
    proc = subprocess.run(
        [
            exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=10:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        shell=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return path.read_bytes()


def test_api_health_and_config_endpoints() -> None:
    mock_model = MagicMock()
    mock_model.name = "veritas_mobilenetv2"

    with patch.object(_registry, "load", lambda *_a, **_kw: setattr(_registry, "model", mock_model)):
        app = create_app()
        with TestClient(app) as client:
            h = client.get("/api/health")
            assert h.status_code == 200
            h_json = h.json()
            assert h_json["status"] == "ok"
            assert h_json["model_loaded"] is True
            assert h_json["limits"]["max_file_size_mb"] == 200

            c = client.get("/api/config")
            assert c.status_code == 200
            c_json = c.json()
            assert "MOV" in c_json["allowed_formats"]
            assert c_json["benchmark_test_roc_auc"] == 0.5835


def test_api_analyze_success_with_mov_upload(tmp_path: Path) -> None:
    mov_bytes = _make_synthetic_mov(tmp_path / "clip.mov")
    mock_model = MagicMock()
    mock_model.name = "veritas_mobilenetv2"
    mock_model.predict.return_value = np.array([[0.2], [0.25], [0.22], [0.21], [0.22]])

    with patch.object(_registry, "load", lambda *_a, **_kw: setattr(_registry, "model", mock_model)):
        app = create_app()
        with TestClient(app) as client:
            resp = client.post(
                "/api/analyze",
                files={"file": ("clip.mov", io.BytesIO(mov_bytes), "video/quicktime")},
            )

    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["filename"] == "clip.mov"
    assert data["normalization"]["original_format"] == "MOV"
    assert data["normalization"]["normalized_width"] == 320
    assert data["normalization"]["normalized_height"] == 240
    assert data["frames_analysed"] == 5
    assert data["model_classification"] == "REAL"
    assert data["fuzzy"]["risk_category"] == "LOW"
    assert len(data["frame_results"]) == 5
    # Must never expose local temp paths.
    assert "veritas_upload_" not in resp.text


def test_api_rejects_unsupported_extension_and_missing_model() -> None:
    mock_model = MagicMock()
    with patch.object(_registry, "load", lambda *_a, **_kw: setattr(_registry, "model", mock_model)):
        app = create_app()
        with TestClient(app) as client:
            bad = client.post(
                "/api/analyze",
                files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
            )
            assert bad.status_code == 400
            assert "Unsupported file format" in bad.json()["detail"]

    # Missing model -> 503
    _registry.model = None
    _registry.model_error = "Trained MobileNetV2 checkpoint is not available locally."
    with patch.object(_registry, "load", lambda *_a, **_kw: None):
        app = create_app()
        with TestClient(app) as client:
            res = client.post(
                "/api/analyze",
                files={"file": ("clip.mp4", io.BytesIO(b"123"), "video/mp4")},
            )
            assert res.status_code == 503


def test_api_blocks_concurrent_overload_with_429() -> None:
    mock_model = MagicMock()
    _registry.model = mock_model
    acquired = _inference_lock.acquire(blocking=False)
    assert acquired
    try:
        with patch.object(_registry, "load", lambda *_a, **_kw: None):
            app = create_app()
            with TestClient(app) as client:
                res = client.post(
                    "/api/analyze",
                    files={"file": ("clip.mp4", io.BytesIO(b"123"), "video/mp4")},
                )
                assert res.status_code == 429
    finally:
        _inference_lock.release()
