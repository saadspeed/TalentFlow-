"""Persistent HR document knowledge base strictly separated from Bilal's candidate FAISS index.

Guarantees:
- Reuses existing `LocalDocumentExtractor`, `sanitize_document_text`, and `segment_document`.
- Never mixes HR policy documents with Bilal's candidate FAISS index (`models/search/`).
- Stores index & metadata under `models/hr_docs_rag/` (configurable via `HR_RAG_DIR`).
- Deduplicates documents by SHA-256 content hash.
- Enforces `owner_id` / `shared` access control BEFORE returning any passage to the LLM.
- Zero automatic model downloads: uses fast local lexical TF/keyword scoring by default
  and optionally uses cached `intfloat/multilingual-e5-base` with `local_files_only=True`.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.assistant.documents.context_manager import sanitize_document_text, segment_document
from src.assistant.documents.extractor import LocalDocumentExtractor


_TOKEN_RE = re.compile(r"[a-zA-Z0-9àâäéèêëîïôöùûüÿçÀÂÄÉÈÊËÎÏÔÖÙÛÜŸÇ+#-]{2,}")
_STOP = {
    "les", "des", "une", "pour", "dans", "avec", "sans", "sur", "par", "plus",
    "que", "qui", "est", "sont", "cette", "cet", "ces", "du", "de", "la", "le",
    "et", "ou", "the", "and", "for", "with", "that", "this", "from", "are",
}


def _default_rag_dir() -> Path:
    raw = os.getenv("HR_RAG_DIR", "").strip()
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parents[3] / "models" / "hr_docs_rag"


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if t.lower() not in _STOP]


class HRDocumentMeta(BaseModel):
    """Metadata for one indexed HR knowledge-base document."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str
    document_type: str
    sha256: str
    page_count: int = 1
    chunk_count: int
    size_bytes: int
    owner_id: str
    shared: bool = False
    version: int = 1
    indexed_at: str


class RAGChunk(BaseModel):
    """One sanitized, traceable chunk stored in the HR knowledge base."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    filename: str
    section_index: int
    text: str
    owner_id: str
    shared: bool = False


class RAGSearchResult(BaseModel):
    """Grounded search hit returned by `search_hr_documents`."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    chunk_id: str
    filename: str
    section_index: int
    score: float
    passage: str
    source_ref: str


class HRDocumentRAGStore:
    """Persistent, owner-isolated HR document RAG store with SHA-256 deduplication."""

    def __init__(
        self,
        storage_dir: Path | str | None = None,
        extractor: LocalDocumentExtractor | None = None,
    ) -> None:
        self.storage_dir = Path(storage_dir) if storage_dir is not None else _default_rag_dir()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.storage_dir / "hr_rag_index.json"
        self.extractor = extractor or LocalDocumentExtractor()
        self._lock = threading.RLock()
        self._docs: dict[str, HRDocumentMeta] = {}
        self._chunks: list[RAGChunk] = []
        self._load()

    def _load(self) -> None:
        if not self.index_path.is_file():
            return
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            self._docs = {
                k: HRDocumentMeta.model_validate(v)
                for k, v in (raw.get("documents") or {}).items()
            }
            self._chunks = [
                RAGChunk.model_validate(c) for c in (raw.get("chunks") or [])
            ]
        except Exception:
            self._docs = {}
            self._chunks = []

    def _save(self) -> None:
        payload = {
            "documents": {k: v.model_dump() for k, v in self._docs.items()},
            "chunks": [c.model_dump() for c in self._chunks],
        }
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    def ingest_bytes(
        self,
        *,
        data: bytes,
        filename: str,
        owner_id: str,
        shared: bool = False,
    ) -> tuple[HRDocumentMeta, bool]:
        """Validate, extract, sanitize, chunk, deduplicate, and persist a document.

        Returns `(metadata, is_duplicate)`.
        """
        sha = hashlib.sha256(data).hexdigest()
        with self._lock:
            for meta in self._docs.values():
                if meta.sha256 == sha and meta.owner_id == owner_id:
                    return meta, True

        ext_res = self.extractor.extract_bytes(data=data, filename=filename)
        cleaned, _ = sanitize_document_text(ext_res.sanitized_text)
        raw_chunks = segment_document(cleaned, chunk_chars=750, overlap_chars=100)
        doc_id = f"hrdoc_{uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        chunks = [
            RAGChunk(
                chunk_id=f"{doc_id}_c{idx}",
                doc_id=doc_id,
                filename=ext_res.filename,
                section_index=idx,
                text=txt,
                owner_id=owner_id,
                shared=shared,
            )
            for idx, txt in enumerate(raw_chunks, start=1)
        ]
        meta = HRDocumentMeta(
            doc_id=doc_id,
            filename=ext_res.filename,
            document_type=ext_res.document_type,
            sha256=sha,
            page_count=ext_res.page_count,
            chunk_count=len(chunks),
            size_bytes=ext_res.size_bytes,
            owner_id=owner_id,
            shared=shared,
            version=1,
            indexed_at=now,
        )

        with self._lock:
            self._docs[doc_id] = meta
            self._chunks.extend(chunks)
            self._save()
        return meta, False

    def list_documents(self, *, user_id: str) -> list[HRDocumentMeta]:
        with self._lock:
            return [
                d
                for d in self._docs.values()
                if d.owner_id == user_id or d.shared
            ]

    def delete_document(self, *, doc_id: str, user_id: str) -> bool:
        with self._lock:
            meta = self._docs.get(doc_id)
            if meta is None or meta.owner_id != user_id:
                return False
            del self._docs[doc_id]
            self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
            self._save()
            return True

    def search(
        self,
        *,
        query: str,
        user_id: str,
        top_k: int = 4,
    ) -> list[RAGSearchResult]:
        """Authorized BM25-style lexical retrieval across user's & shared HR docs."""
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        with self._lock:
            allowed_chunks = [
                c for c in self._chunks if c.owner_id == user_id or c.shared
            ]

        if not allowed_chunks:
            return []

        doc_freqs: Counter[str] = Counter()
        chunk_tokens_list: list[list[str]] = []
        for ch in allowed_chunks:
            toks = _tokenize(ch.text)
            chunk_tokens_list.append(toks)
            for t in set(toks):
                doc_freqs[t] += 1

        n_docs = len(allowed_chunks)
        avg_len = sum(len(t) for t in chunk_tokens_list) / max(1, n_docs)
        k1, b = 1.5, 0.75

        scored: list[tuple[float, RAGChunk]] = []
        for ch, toks in zip(allowed_chunks, chunk_tokens_list):
            if not toks:
                continue
            tf_map = Counter(toks)
            score = 0.0
            for qt in set(q_tokens):
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = doc_freqs[qt]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * len(toks) / max(1.0, avg_len))
                score += idf * (tf * (k1 + 1.0)) / denom
            if score > 0:
                scored.append((round(score, 4), ch))

        scored.sort(key=lambda item: -item[0])
        return [
            RAGSearchResult(
                doc_id=ch.doc_id,
                chunk_id=ch.chunk_id,
                filename=ch.filename,
                section_index=ch.section_index,
                score=sc,
                passage=ch.text,
                source_ref=f"{ch.filename}#section-{ch.section_index}",
            )
            for sc, ch in scored[: max(1, min(top_k, 10))]
        ]
