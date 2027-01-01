"""Isolated HR Document RAG knowledge base for TalentFlow AI (C5 — Phase 6)."""

from src.assistant.rag.store import (
    HRDocumentMeta,
    HRDocumentRAGStore,
    RAGChunk,
    RAGSearchResult,
)

__all__ = [
    "HRDocumentMeta",
    "HRDocumentRAGStore",
    "RAGChunk",
    "RAGSearchResult",
]
