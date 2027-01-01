"""Local CPU Speech-to-Text module using Faster-Whisper INT8 (Phase 10).

Privacy & safety guarantees:
- 100% local execution (no external cloud STT API).
- Validates file extension AND binary magic bytes (WAV, MP3, M4A, WebM).
- Enforces file size and audio duration limits.
- Always deletes temporary files immediately after transcription.
- Never analyzes voice emotions, accent, personality, or professional aptitude.
- Lazy on-demand model loading with explicit unload to protect 16 GB RAM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import os
from pathlib import Path
import re
import tempfile
from time import perf_counter
from typing import Any
import wave

import numpy as np
from pydantic import BaseModel, ConfigDict


ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".webm"}
SUPPORTED_LANGUAGES = {"fr", "en"}


class AudioValidationError(ValueError):
    """Raised when an audio file fails format, size, or duration checks."""


class AudioEngineUnavailableError(RuntimeError):
    """Raised when Faster-Whisper or audio decoding dependencies are unavailable."""


@dataclass(frozen=True)
class AudioConfig:
    model_size: str = field(default_factory=lambda: os.getenv("AUDIO_WHISPER_MODEL", "base"))
    device: str = field(default_factory=lambda: os.getenv("AUDIO_DEVICE", "cpu"))
    compute_type: str = field(default_factory=lambda: os.getenv("AUDIO_COMPUTE_TYPE", "int8"))
    cpu_threads: int = field(default_factory=lambda: int(os.getenv("AUDIO_CPU_THREADS", "4")))
    max_file_bytes: int = field(
        default_factory=lambda: int(os.getenv("AUDIO_MAX_BYTES", str(10 * 1024 * 1024)))
    )
    max_duration_seconds: float = field(
        default_factory=lambda: float(os.getenv("AUDIO_MAX_DURATION_SECONDS", "120.0"))
    )
    unload_after_use: bool = field(
        default_factory=lambda: os.getenv("AUDIO_UNLOAD_AFTER_USE", "true").lower()
        in {"1", "true", "yes", "on"}
    )


class TranscriptionResult(BaseModel):
    """Structured output returned before recruiter confirmation and chat submission."""

    model_config = ConfigDict(extra="forbid")

    text: str
    normalized_text: str
    detected_language: str
    language_probability: float
    duration_seconds: float
    latency_seconds: float
    real_time_factor: float | None = None
    model_name: str
    compute_type: str
    requires_confirmation: bool = True


def detect_audio_format(data: bytes, filename: str) -> str:
    """Verify both extension and binary magic header to prevent forged files."""
    if not data:
        raise AudioValidationError("Audio file is empty.")

    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise AudioValidationError(
            f"Unsupported audio extension '{ext}'. Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}."
        )

    header = data[:16]
    is_wav = len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    is_mp3 = header[:3] == b"ID3" or (
        len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0
    )
    is_m4a = len(header) >= 8 and header[4:8] == b"ftyp"
    is_webm = header[:4] == b"\x1a\x45\xdf\xa3"

    valid_by_ext = {
        ".wav": is_wav,
        ".mp3": is_mp3,
        ".m4a": is_m4a,
        ".webm": is_webm,
    }
    if not valid_by_ext[ext]:
        raise AudioValidationError(
            f"Binary file signature does not match declared '{ext}' audio format."
        )
    return ext


def normalize_transcript(text: str) -> str:
    """Clean whitespace and punctuation spacing without altering user intent."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    cleaned = re.sub(r"\s+([?.!,;:])", r"\1", cleaned)
    return cleaned


def decode_audio_to_16k_mono(path: Path) -> tuple[np.ndarray, float]:
    """Decode WAV/MP3/M4A/WebM to 16kHz mono float32 array compatible with PyAV 19+."""
    try:
        import av

        resampler = av.audio.resampler.AudioResampler(
            format="fltp", layout="mono", rate=16000
        )
        chunks: list[np.ndarray] = []
        with av.open(str(path), mode="r") as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise AudioValidationError("No audio stream found in file.")
            for frame in container.decode(audio_streams[0]):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(arr.reshape(-1).astype(np.float32))
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32))
        if not chunks:
            raise AudioValidationError("Audio file contains no decodable frames.")
        audio = np.concatenate(chunks)
        return audio, len(audio) / 16000.0
    except AudioValidationError:
        raise
    except Exception:
        # Fallback to Python stdlib `wave` for simple PCM WAV files
        if path.suffix.lower() != ".wav":
            raise
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sampwidth != 2:
            raise AudioValidationError("Unsupported WAV sample width.")
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        if rate != 16000 and len(arr) > 0:
            new_len = int(round(len(arr) * 16000 / rate))
            x_old = np.linspace(0.0, 1.0, len(arr))
            x_new = np.linspace(0.0, 1.0, new_len)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
        return arr, len(arr) / 16000.0


class LocalAudioTranscriber:
    """On-demand Faster-Whisper CPU INT8 transcriber with guaranteed temp cleanup."""

    def __init__(
        self,
        config: AudioConfig | None = None,
        model_loader: Any | None = None,
    ) -> None:
        self.config = config or AudioConfig()
        self._model_loader = model_loader
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self._model_loader is not None:
            self._model = self._model_loader()
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise AudioEngineUnavailableError(
                "faster-whisper is not installed in the current Python environment."
            ) from exc

        self._model = WhisperModel(
            self.config.model_size,
            device=self.config.device,
            compute_type=self.config.compute_type,
            cpu_threads=self.config.cpu_threads,
        )
        return self._model

    def unload(self) -> None:
        """Release Whisper model from RAM so Llama 3.1 8B has full memory headroom."""
        self._model = None
        gc.collect()

    def transcribe_bytes(
        self,
        data: bytes,
        filename: str = "audio.wav",
        language: str | None = None,
    ) -> TranscriptionResult:
        """Validate, transcribe locally, delete temp file, and return normalized text."""
        if len(data) > self.config.max_file_bytes:
            raise AudioValidationError(
                f"Audio file exceeds maximum size of {self.config.max_file_bytes} bytes."
            )

        ext = detect_audio_format(data, filename)
        if language is not None and language not in SUPPORTED_LANGUAGES:
            raise AudioValidationError(
                f"Unsupported language hint '{language}'. Supported: {sorted(SUPPORTED_LANGUAGES)}."
            )

        tmp_path: Path | None = None
        start = perf_counter()
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(data)
                tmp_path = Path(tmp.name)

            model = self._get_model()
            audio_input: Any
            if self._model_loader is None:
                audio_input, pre_duration = decode_audio_to_16k_mono(tmp_path)
                if pre_duration > self.config.max_duration_seconds:
                    raise AudioValidationError(
                        f"Audio duration ({pre_duration:.1f}s) exceeds maximum allowed "
                        f"({self.config.max_duration_seconds:.1f}s)."
                    )
            else:
                audio_input = str(tmp_path)
                pre_duration = 0.0

            segments, info = model.transcribe(
                audio_input,
                language=language,
                beam_size=1,
                vad_filter=False,
            )

            duration = float(getattr(info, "duration", 0.0) or pre_duration)
            if duration > self.config.max_duration_seconds:
                raise AudioValidationError(
                    f"Audio duration ({duration:.1f}s) exceeds maximum allowed "
                    f"({self.config.max_duration_seconds:.1f}s)."
                )

            raw_text = " ".join(
                str(getattr(seg, "text", "")).strip() for seg in segments
            ).strip()
            normalized = normalize_transcript(raw_text)
            if not normalized:
                raise AudioValidationError(
                    "No intelligible speech could be transcribed from the audio file."
                )

            latency = round(perf_counter() - start, 3)
            rtf = round(latency / duration, 3) if duration > 0 else None

            return TranscriptionResult(
                text=raw_text,
                normalized_text=normalized,
                detected_language=str(getattr(info, "language", language or "unknown")),
                language_probability=round(
                    float(getattr(info, "language_probability", 0.0) or 0.0), 4
                ),
                duration_seconds=round(duration, 3),
                latency_seconds=latency,
                real_time_factor=rtf,
                model_name=f"faster-whisper-{self.config.model_size}",
                compute_type=self.config.compute_type,
                requires_confirmation=True,
            )
        except (AudioValidationError, AudioEngineUnavailableError):
            raise
        except Exception as exc:
            raise AudioEngineUnavailableError(
                f"Audio transcription failed ({type(exc).__name__}): {exc}"
            ) from exc
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if self.config.unload_after_use:
                self.unload()
