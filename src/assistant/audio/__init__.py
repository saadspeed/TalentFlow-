"""Audio Speech-to-Text extension for TalentFlow AI Assistant (Phase 10)."""

from src.assistant.audio.metrics import compute_cer, compute_wer
from src.assistant.audio.transcriber import (
    ALLOWED_AUDIO_EXTENSIONS,
    AudioConfig,
    AudioEngineUnavailableError,
    AudioValidationError,
    LocalAudioTranscriber,
    TranscriptionResult,
    detect_audio_format,
    normalize_transcript,
)

__all__ = [
    "ALLOWED_AUDIO_EXTENSIONS",
    "AudioConfig",
    "AudioEngineUnavailableError",
    "AudioValidationError",
    "LocalAudioTranscriber",
    "TranscriptionResult",
    "compute_cer",
    "compute_wer",
    "detect_audio_format",
    "normalize_transcript",
]
