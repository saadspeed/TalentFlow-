"""Multimodal document extraction and context budgeting for TalentFlow AI (C5)."""

from src.assistant.documents.context_manager import (
    DocumentContextInput,
    PreparedDocumentContext,
    estimate_tokens,
    prepare_document_context,
    sanitize_document_text,
    segment_document,
    select_relevant_passages,
)
from src.assistant.documents.extractor import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    DocumentEngineUnavailableError,
    DocumentExtractionResult,
    DocumentExtractorConfig,
    DocumentValidationError,
    LocalDocumentExtractor,
)

__all__ = [
    "ALLOWED_DOCUMENT_EXTENSIONS",
    "DocumentContextInput",
    "DocumentEngineUnavailableError",
    "DocumentExtractionResult",
    "DocumentExtractorConfig",
    "DocumentValidationError",
    "LocalDocumentExtractor",
    "PreparedDocumentContext",
    "estimate_tokens",
    "prepare_document_context",
    "sanitize_document_text",
    "segment_document",
    "select_relevant_passages",
]
