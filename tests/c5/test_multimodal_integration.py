"""Multimodal Audio & Image (incl. WEBP & MIME validation) tests for C5 Assistant."""

from __future__ import annotations

import io
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.main import app
from backend.routers.assistant import (
    get_assistant_agent,
    get_audio_transcriber,
    get_image_ocr,
    get_session_store,
    get_tracker,
)
from src.assistant.audio import TranscriptionResult
from src.assistant.state import AgentResponse
from src.assistant.vision import ImageValidationError, OCRExtractionResult, detect_image_format


def _make_webp_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), color=(255, 255, 255)).save(buf, format="WEBP")
    return buf.getvalue()


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_detect_image_format_accepts_valid_webp_and_rejects_spoofed():
    webp_bytes = _make_webp_bytes()
    assert detect_image_format(webp_bytes, "cv_scan.webp") == ".webp"

    with pytest.raises(ImageValidationError, match="WEBP"):
        detect_image_format(b"not-a-webp-header-1234", "fake.webp")

    with pytest.raises(ImageValidationError, match="Unsupported"):
        detect_image_format(b"GIF89a123456", "anim.gif")


def test_image_extract_endpoint_accepts_webp_and_rejects_bad_mime_and_oversize():
    fake_ocr = MagicMock()
    fake_ocr.config.max_file_bytes = 1024
    fake_ocr.extract_bytes.return_value = OCRExtractionResult(
        extracted_text="Python FastAPI",
        sanitized_text="Python FastAPI",
        mean_confidence=91.5,
        languages_used="eng",
        width=64,
        height=32,
        latency_seconds=0.12,
    )
    fake_tracker = MagicMock()

    app.dependency_overrides[get_image_ocr] = lambda: fake_ocr
    app.dependency_overrides[get_tracker] = lambda: fake_tracker
    try:
        client = TestClient(app)

        # 1. Valid WEBP upload
        r_ok = client.post(
            "/api/assistant/image/extract",
            files={"file": ("doc.webp", _make_webp_bytes(), "image/webp")},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["sanitized_text"] == "Python FastAPI"

        # 2. Disallowed MIME type -> 400
        r_mime = client.post(
            "/api/assistant/image/extract",
            files={"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
        )
        assert r_mime.status_code == 400

        # 3. Oversized file -> 413
        r_big = client.post(
            "/api/assistant/image/extract",
            files={"file": ("big.png", b"\x89PNG\r\n\x1a\n" + b"0" * 2048, "image/png")},
        )
        assert r_big.status_code == 413

        # 4. Image with no text -> 200 with empty sanitized_text
        fake_ocr.extract_bytes.return_value = OCRExtractionResult(
            extracted_text="",
            sanitized_text="",
            mean_confidence=None,
            languages_used="eng",
            width=64,
            height=32,
            latency_seconds=0.08,
        )
        r_empty = client.post(
            "/api/assistant/image/extract",
            files={"file": ("blank.png", _make_png_bytes(), "image/png")},
        )
        assert r_empty.status_code == 200
        assert r_empty.json()["sanitized_text"] == ""
    finally:
        app.dependency_overrides.clear()


def test_audio_transcribe_endpoint_valid_empty_and_oversize():
    fake_transcriber = MagicMock()
    fake_transcriber.config.max_file_bytes = 512
    fake_transcriber.transcribe_bytes.return_value = TranscriptionResult(
        text="",
        normalized_text="",
        detected_language="fr",
        language_probability=0.95,
        duration_seconds=1.2,
        latency_seconds=0.3,
        real_time_factor=0.25,
        model_name="base",
        compute_type="int8",
    )
    fake_tracker = MagicMock()

    app.dependency_overrides[get_audio_transcriber] = lambda: fake_transcriber
    app.dependency_overrides[get_tracker] = lambda: fake_tracker
    try:
        client = TestClient(app)

        # Empty transcription handled cleanly
        r_empty = client.post(
            "/api/assistant/audio/transcribe",
            files={"file": ("silence.webm", b"\x1a\x45\xdf\xa3" + b"0" * 32, "audio/webm")},
        )
        assert r_empty.status_code == 200
        assert r_empty.json()["normalized_text"] == ""

        # Oversized audio -> 413
        r_big = client.post(
            "/api/assistant/audio/transcribe",
            files={"file": ("huge.webm", b"0" * 1024, "audio/webm")},
        )
        assert r_big.status_code == 413
    finally:
        app.dependency_overrides.clear()


def test_text_chat_without_files_remains_intact():
    fake_agent = MagicMock()
    fake_agent.config = MagicMock()
    fake_agent.invoke.return_value = AgentResponse(
        conversation_id="sess_text_only",
        reply="Réponse textuelle OK.",
        status="completed",
        model="llama3.1:8b",
        tool_calls_used=[],
        sources=[],
        latency_seconds=0.5,
    )
    fake_store = MagicMock()
    fake_store.create_session.return_value = MagicMock(
        session_id="sess_text_only",
        active_candidate_id=None,
        active_job_id=None,
        messages=[],
    )
    fake_tracker = MagicMock()

    app.dependency_overrides[get_assistant_agent] = lambda: fake_agent
    app.dependency_overrides[get_session_store] = lambda: fake_store
    app.dependency_overrides[get_tracker] = lambda: fake_tracker
    try:
        client = TestClient(app)
        resp = client.post("/api/assistant/chat", json={"message": "Bonjour", "history": []})
        assert resp.status_code == 200
        assert resp.json()["reply"] == "Réponse textuelle OK."
    finally:
        app.dependency_overrides.clear()
