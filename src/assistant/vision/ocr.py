"""Local CPU Image OCR module using Tesseract + Pillow (Phase 11).

Privacy & safety guarantees:
- 100% local execution (no external cloud OCR/vision API).
- Validates extension, binary magic bytes (PNG/JPG/JPEG), file size, and pixel count
  (decompression bomb protection).
- Processes images in memory (zero temporary files left on disk).
- Treats extracted OCR text strictly as untrusted data and sanitizes embedded
  prompt-injection directives.
- Never analyzes faces, physical appearance, or protected personal traits.
- Does NOT reimplement Module 3 (CV Analysis): only extracts raw text for
  recruiter confirmation before sending to the LangGraph assistant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import os
from pathlib import Path
import re
import shutil
from time import perf_counter
from typing import Any

from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict

from src.assistant.guardrails import _UNTRUSTED_INJECTION_LINES


ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


class ImageValidationError(ValueError):
    """Raised when an image fails format, size, or pixel-limit validation."""


class OCREngineUnavailableError(RuntimeError):
    """Raised when pytesseract or the Tesseract binary is unavailable."""


@dataclass(frozen=True)
class VisionConfig:
    tesseract_cmd: str | None = field(
        default_factory=lambda: os.getenv("TESSERACT_CMD") or None
    )
    preferred_languages: str = field(
        default_factory=lambda: os.getenv("OCR_LANGUAGES", "fra+eng")
    )
    max_file_bytes: int = field(
        default_factory=lambda: int(os.getenv("IMAGE_MAX_BYTES", str(8 * 1024 * 1024)))
    )
    max_pixels: int = field(
        default_factory=lambda: int(os.getenv("IMAGE_MAX_PIXELS", "16000000"))
    )
    max_extracted_chars: int = field(
        default_factory=lambda: int(os.getenv("OCR_MAX_EXTRACTED_CHARS", "4000"))
    )


class OCRExtractionResult(BaseModel):
    """Structured OCR result returned for recruiter review before chat submission."""

    model_config = ConfigDict(extra="forbid")

    extracted_text: str
    sanitized_text: str
    mean_confidence: float | None = None
    languages_used: str
    width: int
    height: int
    latency_seconds: float
    injection_patterns_sanitized: int = 0
    engine_name: str = "tesseract-ocr"
    requires_confirmation: bool = True


def detect_image_format(data: bytes, filename: str) -> str:
    """Validate extension and binary magic header (PNG, JPEG, or WEBP)."""
    if not data:
        raise ImageValidationError("Image file is empty.")

    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported image extension '{ext}'. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}."
        )

    is_png = data[:8] == b"\x89PNG\r\n\x1a\n"
    is_jpeg = data[:3] == b"\xff\xd8\xff"
    is_webp = len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"

    if ext == ".png" and not is_png:
        raise ImageValidationError("Binary header does not match PNG signature.")
    if ext in {".jpg", ".jpeg"} and not is_jpeg:
        raise ImageValidationError("Binary header does not match JPEG signature.")
    if ext == ".webp" and not is_webp:
        raise ImageValidationError("Binary header does not match WEBP signature.")
    return ext


def preprocess_image_for_ocr(img: Image.Image) -> Image.Image:
    """Lightweight Pillow preprocessing (grayscale, autocontrast, mild sharpen)."""
    gray = ImageOps.grayscale(img)
    contrasted = ImageOps.autocontrast(gray)
    return contrasted.filter(ImageFilter.SHARPEN)


def sanitize_ocr_text(text: str, max_chars: int = 4000) -> tuple[str, int]:
    """Treat OCR text as untrusted data and neutralize embedded prompt injections."""
    matches = _UNTRUSTED_INJECTION_LINES.findall(text or "")
    cleaned = _UNTRUSTED_INJECTION_LINES.sub("[REDACTED_INSTRUCTION]", text or "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3] + "..."
    return cleaned, len(matches)


def resolve_tesseract_binary(configured_cmd: str | None = None) -> str | None:
    """Resolve Tesseract executable portably across Linux/Docker and Windows."""
    if configured_cmd and Path(configured_cmd).exists():
        return configured_cmd
    from_path = shutil.which("tesseract")
    if from_path:
        return from_path
    # Standard Windows installer fallback without hardcoding in business logic
    win_default = Path(os.environ.get("ProgramFiles", "")) / "Tesseract-OCR" / "tesseract.exe"
    if win_default.is_file():
        return str(win_default)
    return None


class LocalImageOCR:
    """Local CPU Tesseract + Pillow OCR extractor with strict security checks."""

    def __init__(
        self,
        config: VisionConfig | None = None,
        ocr_runner: Any | None = None,
    ) -> None:
        self.config = config or VisionConfig()
        self._ocr_runner = ocr_runner

    def _select_languages(self, pytesseract_mod: Any) -> str:
        requested = [p.strip() for p in self.config.preferred_languages.split("+") if p.strip()]
        try:
            available = set(pytesseract_mod.get_languages(config=""))
        except Exception:
            return "eng"
        kept = [lang for lang in requested if lang in available]
        if kept:
            return "+".join(kept)
        if "eng" in available:
            return "eng"
        return next(iter(available), "eng")

    def extract_bytes(
        self,
        data: bytes,
        filename: str = "document.png",
    ) -> OCRExtractionResult:
        """Validate image, preprocess in memory, run local OCR, and sanitize text."""
        if len(data) > self.config.max_file_bytes:
            raise ImageValidationError(
                f"Image file exceeds maximum size of {self.config.max_file_bytes} bytes."
            )

        detect_image_format(data, filename)
        start = perf_counter()

        Image.MAX_IMAGE_PIXELS = self.config.max_pixels
        try:
            with Image.open(io.BytesIO(data)) as raw_img:
                raw_img.verify()
            with Image.open(io.BytesIO(data)) as img:
                width, height = img.size
                if width * height > self.config.max_pixels:
                    raise ImageValidationError(
                        f"Image resolution ({width}x{height}) exceeds maximum allowed pixels."
                    )
                processed = preprocess_image_for_ocr(img)
        except ImageValidationError:
            raise
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise ImageValidationError(f"Invalid or corrupted image file: {exc}") from exc

        if self._ocr_runner is not None:
            raw_text, mean_conf, langs_used = self._ocr_runner(processed)
        else:
            try:
                import pytesseract
            except ImportError as exc:
                raise OCREngineUnavailableError(
                    "pytesseract is not installed in the current Python environment."
                ) from exc

            binary = resolve_tesseract_binary(self.config.tesseract_cmd)
            if not binary:
                raise OCREngineUnavailableError(
                    "Tesseract OCR binary was not found. Set TESSERACT_CMD or install tesseract-ocr."
                )
            pytesseract.pytesseract.tesseract_cmd = binary
            langs_used = self._select_languages(pytesseract)

            try:
                ocr_data = pytesseract.image_to_data(
                    processed,
                    lang=langs_used,
                    output_type=pytesseract.Output.DICT,
                )
                raw_text = pytesseract.image_to_string(processed, lang=langs_used)
                confs = [
                    float(c)
                    for c in ocr_data.get("conf", [])
                    if str(c).lstrip("-").replace(".", "", 1).isdigit() and float(c) >= 0
                ]
                mean_conf = round((sum(confs) / len(confs)) / 100.0, 4) if confs else None
            except Exception as exc:
                raise OCREngineUnavailableError(
                    f"Tesseract OCR execution failed ({type(exc).__name__}): {exc}"
                ) from exc

        sanitized, redacted_count = sanitize_ocr_text(
            raw_text, max_chars=self.config.max_extracted_chars
        )
        latency = round(perf_counter() - start, 3)

        return OCRExtractionResult(
            extracted_text=raw_text.strip(),
            sanitized_text=sanitized,
            mean_confidence=mean_conf,
            languages_used=langs_used,
            width=width,
            height=height,
            latency_seconds=latency,
            injection_patterns_sanitized=redacted_count,
            requires_confirmation=True,
        )
