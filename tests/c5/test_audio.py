"""Unit tests for Phase 10 Audio STT module and FastAPI `/api/assistant/audio/transcribe`."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from backend.main import app
from backend.routers.assistant import get_audio_transcriber, get_tracker
from mlops.tracking import TrackingManager
from src.assistant.audio import (
    AudioConfig,
    AudioEngineUnavailableError,
    AudioValidationError,
    LocalAudioTranscriber,
    compute_cer,
    compute_wer,
    detect_audio_format,
)


FAKE_WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 40


def test_wer_and_cer_metrics():
    assert compute_wer("Find 5 candidates with Python", "find 5 candidates with python.") == 0.0
    assert compute_cer("job_00001", "job_00001") == 0.0
    assert 0.0 < compute_wer("Find 5 candidates", "Find 3 candidates") < 1.0


def test_audio_format_validation_rejects_forged_and_unsupported():
    assert detect_audio_format(FAKE_WAV, "question.wav") == ".wav"
    assert detect_audio_format(b"ID3\x03\x00\x00\x00\x00\x00\x00\x00\x00", "q.mp3") == ".mp3"
    assert detect_audio_format(b"\x00\x00\x00\x18ftypM4A ", "q.m4a") == ".m4a"
    assert detect_audio_format(b"\x1a\x45\xdf\xa3\x00\x00\x00\x00", "q.webm") == ".webm"

    with pytest.raises(AudioValidationError):
        detect_audio_format(b"not a real wav file", "fake.wav")
    with pytest.raises(AudioValidationError):
        detect_audio_format(b"anything", "script.exe")
    with pytest.raises(AudioValidationError):
        detect_audio_format(b"", "empty.wav")


def test_transcriber_cleans_temp_file_and_enforces_limits():
    captured_paths: list[str] = []

    class _FakeWhisper:
        def transcribe(self, path, language=None, beam_size=1, vad_filter=False):
            captured_paths.append(path)
            return (
                [SimpleNamespace(text=" Donne-moi les détails de job_00001 . ")],
                SimpleNamespace(language="fr", language_probability=0.98, duration=3.5),
            )

    t = LocalAudioTranscriber(
        config=AudioConfig(max_file_bytes=200, max_duration_seconds=30.0, unload_after_use=True),
        model_loader=lambda: _FakeWhisper(),
    )
    res = t.transcribe_bytes(FAKE_WAV, filename="q.wav", language="fr")
    assert res.normalized_text == "Donne-moi les détails de job_00001."
    assert res.detected_language == "fr"
    assert res.requires_confirmation is True
    assert t._model is None  # unloaded to save RAM
    from pathlib import Path

    assert not Path(captured_paths[0]).exists()  # temp file deleted!

    # Oversized file rejected
    with pytest.raises(AudioValidationError):
        t.transcribe_bytes(FAKE_WAV + b"\x00" * 300, filename="big.wav")


def test_audio_endpoint_success_invalid_and_engine_unavailable():
    fake_transcriber = MagicMock(spec=LocalAudioTranscriber)
    fake_transcriber.config = AudioConfig(max_file_bytes=1024)
    fake_transcriber.transcribe_bytes.return_value = MagicMock(
        text="List jobs",
        normalized_text="List jobs",
        detected_language="en",
        language_probability=0.99,
        duration_seconds=2.0,
        latency_seconds=0.4,
        real_time_factor=0.2,
        model_name="faster-whisper-base",
        compute_type="int8",
        requires_confirmation=True,
    )
    tracker = MagicMock(spec=TrackingManager)
    tracker.log_module_experiment.return_value = {"tracked": True, "run_id": "aud-1", "error": None}

    app.dependency_overrides[get_audio_transcriber] = lambda: fake_transcriber
    app.dependency_overrides[get_tracker] = lambda: tracker
    client = TestClient(app)
    try:
        r = client.post(
            "/api/assistant/audio/transcribe",
            files={"file": ("voice.wav", FAKE_WAV, "audio/wav")},
            headers={"X-Recruiter-Id": "alice"},
        )
        assert r.status_code == 200
        assert r.json()["normalized_text"] == "List jobs"
        assert r.json()["requires_confirmation"] is True
        # Ensure no transcript text logged to MLflow
        logged_hparams = tracker.log_module_experiment.call_args.kwargs["hyperparameters"]
        assert "text" not in logged_hparams

        # Engine unavailable -> 503
        fake_transcriber.transcribe_bytes.side_effect = AudioEngineUnavailableError("missing")
        r_503 = client.post(
            "/api/assistant/audio/transcribe",
            files={"file": ("voice.wav", FAKE_WAV, "audio/wav")},
            headers={"X-Recruiter-Id": "alice"},
        )
        assert r_503.status_code == 503
    finally:
        app.dependency_overrides.clear()
