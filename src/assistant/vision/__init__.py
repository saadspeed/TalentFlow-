"""Image OCR extension for TalentFlow AI Assistant (Phase 11)."""

from src.assistant.vision.ocr import (
    ALLOWED_IMAGE_EXTENSIONS,
    ImageValidationError,
    LocalImageOCR,
    OCREngineUnavailableError,
    OCRExtractionResult,
    VisionConfig,
    detect_image_format,
    preprocess_image_for_ocr,
    resolve_tesseract_binary,
    sanitize_ocr_text,
)

__all__ = [
    "ALLOWED_IMAGE_EXTENSIONS",
    "ImageValidationError",
    "LocalImageOCR",
    "OCREngineUnavailableError",
    "OCRExtractionResult",
    "VisionConfig",
    "detect_image_format",
    "preprocess_image_for_ocr",
    "resolve_tesseract_binary",
    "sanitize_ocr_text",
]
