"""Embedding provider interface and adapters for Module 4.

Integrates Team Member 2's shared C2 E5 engine (`src.search.get_shared_embedding_engine`):
- Model: `intfloat/multilingual-e5-base` (dimension 768, L2-normalized float32)
- `encode_queries()` for job descriptions (`query: ` prefix)
- `encode_passages()` for candidate profiles (`passage: ` prefix)
- Thread-safe candidate embedding cache keyed by (model, max_seq_length, candidate_id, text_sha256)
- Preserves exact unscaled `semantic_cosine_raw` as the reference measurement.
- Never silently substitutes another embedding model or presents lexical similarity as semantic.
"""

from __future__ import annotations

import hashlib
import os
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.matching.embedding_cache import (
    CACHE_SCHEMA_VERSION,
    DEFAULT_CACHE_DIR,
    CacheSignature,
    PersistentEmbeddingCache,
    resolve_hf_model_revision,
)
from src.matching.schemas import (
    CandidateProfile,
    ComponentStatus,
    JobOfferProfile,
    SemanticSimilarityResult,
)


def cosine_to_percentage(cosine_val: float) -> float:
    """Linearly clamp cosine similarity in [-1, 1] to [0, 100].

    NOTE: For anisotropic encoders such as E5, cosine * 100 is NOT a calibrated
    probability or percentage of compatibility. Always inspect `semantic_cosine_raw`.
    """
    clamped = max(0.0, min(1.0, float(cosine_val)))
    return round(clamped * 100.0, 2)


def map_cosine_to_score(
    raw_cosine: float,
    mode: str = "raw_cosine_0_100",
    *,
    cal_min: float | None = None,
    cal_max: float | None = None,
) -> tuple[float | None, list[str]]:
    """Map raw cosine similarity to an optional [0, 100] score according to explicit config."""
    warnings: list[str] = []
    if mode == "none":
        return None, [
            "semantic_score_mode='none': semantic_cosine_raw is reported as the reference "
            "measurement and excluded from the weighted final_score."
        ]
    if mode == "linear_calibrated":
        if cal_min is None or cal_max is None or cal_max <= cal_min:
            raise ValueError(
                "semantic_score_mode='linear_calibrated' requires semantic_calibration_min "
                "< semantic_calibration_max."
            )
        scaled = (float(raw_cosine) - cal_min) / (cal_max - cal_min)
        clamped = max(0.0, min(1.0, scaled))
        warnings.append(
            f"semantic_score uses caller-supplied linear calibration [{cal_min}, {cal_max}] "
            "from semantic_cosine_raw."
        )
        return round(clamped * 100.0, 2), warnings
    if mode == "raw_cosine_0_100":
        return cosine_to_percentage(raw_cosine), warnings
    raise ValueError(f"Unsupported semantic_score_mode: {mode!r}")


def _compute_vector_cosine(
    vec_a: Sequence[float] | np.ndarray,
    vec_b: Sequence[float] | np.ndarray,
) -> float:
    a = np.asarray(vec_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size == 0:
        raise ValueError("Embedding vectors must be non-empty.")
    if a.shape != b.shape:
        raise ValueError(
            f"Embedding dimension mismatch: candidate has {a.shape[0]}, job has {b.shape[0]}."
        )
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Embedding vectors contain NaN or infinite values.")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


class EmbeddingProvider(ABC):
    """Abstract interface that any embedding model or fallback must implement."""

    provider_name: str = "abstract"
    model_name: str | None = None
    is_semantic: bool = False
    embedding_dim: int | None = None

    @abstractmethod
    def compute_similarity(
        self, candidate: CandidateProfile, job: JobOfferProfile
    ) -> SemanticSimilarityResult:
        """Compute similarity between candidate and job."""

    def compute_batch_similarity(
        self, candidates: Sequence[CandidateProfile], job: JobOfferProfile
    ) -> list[SemanticSimilarityResult]:
        """Compute similarity for one job against many candidates."""
        return [self.compute_similarity(cand, job) for cand in candidates]


class NullEmbeddingProvider(EmbeddingProvider):
    """Explicit unavailable provider (no fallback)."""

    provider_name = "none"
    model_name = None
    is_semantic = False

    def compute_similarity(
        self, candidate: CandidateProfile, job: JobOfferProfile
    ) -> SemanticSimilarityResult:
        return SemanticSimilarityResult(
            semantic_cosine_raw=None,
            semantic_score=None,
            lexical_fallback_score=None,
            status=ComponentStatus.UNAVAILABLE,
            method="unavailable",
            calibration_mode="none",
            provider_name=self.provider_name,
            model_name=None,
            is_semantic=False,
            cosine_similarity=None,
            warnings=[
                "Semantic embedding provider is disabled; semantic_score is unavailable."
            ],
        )


class C2E5EmbeddingProvider(EmbeddingProvider):
    """Adapter for Team Member 2's shared C2 E5 embedding engine (`src.search`).

    - Always reuses `get_shared_embedding_engine()` (never instantiates a second model).
    - Encodes job descriptions with `encode_queries()` (`query: ` prefix).
    - Encodes candidate profiles with `encode_passages()` (`passage: ` prefix).
    - Caches candidate passage embeddings and job query embeddings in memory
      so repeated recommendation calls never re-encode unchanged texts.
    - Preserves `semantic_cosine_raw` as the exact reference measurement.
    """

    provider_name = "c2_e5_shared_engine"
    is_semantic = True

    def __init__(
        self,
        *,
        engine: Any | None = None,
        score_mode: str = "raw_cosine_0_100",
        calibration_min: float | None = None,
        calibration_max: float | None = None,
        persist_dir: str | Path | None = None,
        model_revision: str | None = None,
    ) -> None:
        self._engine = engine
        self.score_mode = score_mode
        self.calibration_min = calibration_min
        self.calibration_max = calibration_max
        self.model_name: str | None = (
            getattr(engine, "model_name", None) if engine is not None else "intfloat/multilingual-e5-base"
        )
        self.embedding_dim: int | None = (
            getattr(engine, "expected_dim", None) if engine is not None else 768
        )
        self._explicit_revision = model_revision
        self._persistent_cache: PersistentEmbeddingCache | None = (
            PersistentEmbeddingCache(persist_dir) if persist_dir is not None else None
        )
        self._cache_lock = threading.Lock()
        self._candidate_cache: dict[tuple[str, int, str, str], np.ndarray] = {}
        self._job_cache: dict[tuple[str, int, str, str], np.ndarray] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._disk_hits = 0
        self._disk_reencoded = 0
        self._disk_updates = 0
        self._disk_pruned = 0

    def _get_engine(self) -> Any:
        if self._engine is None:
            from src.search import get_shared_embedding_engine

            self._engine = get_shared_embedding_engine()
            self.model_name = getattr(self._engine, "model_name", self.model_name)
            self.embedding_dim = getattr(self._engine, "expected_dim", self.embedding_dim)
        return self._engine

    def _build_cache_signature(self, engine: Any) -> CacheSignature:
        model_name = str(getattr(engine, "model_name", self.model_name or "unknown"))
        revision = self._explicit_revision or str(
            getattr(engine, "model_revision", "") or resolve_hf_model_revision(model_name)
        )
        max_len = int(getattr(engine, "max_seq_length", 512))
        passage_prefix = str(getattr(engine, "passage_prefix", "passage: "))
        dim = int(getattr(engine, "expected_dim", self.embedding_dim or 768))
        return CacheSignature(
            schema_version=CACHE_SCHEMA_VERSION,
            model_name=model_name,
            model_revision=revision,
            max_seq_length=max_len,
            passage_prefix=passage_prefix,
            embedding_dim=dim,
        )

    def cache_stats(self) -> dict[str, Any]:
        """Return cache hit/miss counters, persistence stats, and entry counts."""
        with self._cache_lock:
            return {
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "disk_hits": self._disk_hits,
                "disk_reencoded": self._disk_reencoded,
                "disk_updates": self._disk_updates,
                "disk_pruned": self._disk_pruned,
                "candidate_entries": len(self._candidate_cache),
                "disk_entries": self._persistent_cache.entry_count() if self._persistent_cache else 0,
                "job_entries": len(self._job_cache),
                "persistent_cache_enabled": self._persistent_cache is not None,
                "persistent_cache_dir": (
                    str(self._persistent_cache.cache_dir) if self._persistent_cache else None
                ),
            }

    def clear_cache(self, *, clear_disk: bool = False) -> None:
        """Clear in-memory caches (and optionally delete persistent disk cache files)."""
        with self._cache_lock:
            self._candidate_cache.clear()
            self._job_cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0
            self._disk_hits = 0
            self._disk_reencoded = 0
            self._disk_updates = 0
            self._disk_pruned = 0
        if clear_disk and self._persistent_cache is not None:
            self._persistent_cache.clear_disk()

    def prune_persistent_cache(self, active_candidate_ids: set[str]) -> int:
        """Remove stale candidates no longer in `active_candidate_ids` from disk & memory."""
        if self._persistent_cache is None:
            return 0
        engine = self._get_engine()
        sig = self._build_cache_signature(engine)
        stale_in_mem = [
            key
            for key in self._candidate_cache
            if key[2] not in active_candidate_ids
        ]
        with self._cache_lock:
            for key in stale_in_mem:
                del self._candidate_cache[key]
        self._persistent_cache.ensure_loaded(sig)
        with self._persistent_cache._lock:
            existing_ids = set(self._persistent_cache._entries.keys())
        to_remove = existing_ids - active_candidate_ids
        removed = self._persistent_cache.remove_candidates(sig, to_remove, persist=True)
        with self._cache_lock:
            self._disk_pruned += removed
        return removed

    def _cache_namespace(self, engine: Any) -> tuple[str, int]:
        model = str(getattr(engine, "model_name", self.model_name or "unknown"))
        max_len = int(getattr(engine, "max_seq_length", 512))
        return model, max_len

    def _get_job_vector(self, job: JobOfferProfile, engine: Any) -> np.ndarray | None:
        if job.embedding is not None:
            return np.asarray(job.embedding, dtype=np.float32).reshape(-1)
        job_text = job.build_job_text()
        if not job_text:
            return None
        model, max_len = self._cache_namespace(engine)
        key = (model, max_len, job.job_id, _text_digest(job_text))
        with self._cache_lock:
            cached = self._job_cache.get(key)
            if cached is not None:
                self._cache_hits += 1
                return cached
            self._cache_misses += 1

        vec = np.asarray(engine.encode_queries([job_text]), dtype=np.float32)[0]
        with self._cache_lock:
            self._job_cache[key] = vec
        return vec

    def _get_candidate_vectors(
        self,
        candidates: Sequence[CandidateProfile],
        engine: Any,
        *,
        prune_persistent: bool = False,
    ) -> list[np.ndarray | None]:
        model, max_len = self._cache_namespace(engine)
        signature = (
            self._build_cache_signature(engine)
            if self._persistent_cache is not None
            else None
        )
        if self._persistent_cache is not None and signature is not None:
            self._persistent_cache.ensure_loaded(signature)

        results: list[np.ndarray | None] = [None] * len(candidates)
        to_encode_indices: list[int] = []
        to_encode_keys: list[tuple[str, int, str, str]] = []
        to_encode_meta: list[tuple[str, str, str]] = []  # (candidate_id, digest, source)
        to_encode_texts: list[str] = []

        for idx, cand in enumerate(candidates):
            if cand.embedding is not None:
                results[idx] = np.asarray(cand.embedding, dtype=np.float32).reshape(-1)
                continue
            cand_text = cand.build_profile_text()
            if not cand_text:
                continue
            digest = _text_digest(cand_text)
            key = (model, max_len, cand.candidate_id, digest)
            with self._cache_lock:
                cached = self._candidate_cache.get(key)
                if cached is not None:
                    self._cache_hits += 1
                    results[idx] = cached
                    continue

            # Tier 2: check persistent disk cache before encoding
            if self._persistent_cache is not None and signature is not None:
                disk_vec = self._persistent_cache.get(signature, cand.candidate_id, digest)
                if disk_vec is not None:
                    with self._cache_lock:
                        self._candidate_cache[key] = disk_vec
                        self._cache_hits += 1
                        self._disk_hits += 1
                    results[idx] = disk_vec
                    continue

            with self._cache_lock:
                self._cache_misses += 1
            to_encode_indices.append(idx)
            to_encode_keys.append(key)
            to_encode_meta.append(
                (cand.candidate_id, digest, cand.skills_extraction_origin or cand.source_dataset or "unknown")
            )
            to_encode_texts.append(cand_text)

        if to_encode_texts:
            encoded = np.asarray(engine.encode_passages(to_encode_texts), dtype=np.float32)
            if encoded.ndim != 2 or encoded.shape[0] != len(to_encode_texts):
                raise ValueError(
                    f"encode_passages returned unexpected shape {encoded.shape} "
                    f"for {len(to_encode_texts)} candidates."
                )
            upsert_items: list[tuple[str, str, np.ndarray, str]] = []
            with self._cache_lock:
                for pos, orig_idx in enumerate(to_encode_indices):
                    vec = encoded[pos]
                    self._candidate_cache[to_encode_keys[pos]] = vec
                    results[orig_idx] = vec
                    cid, digest, source = to_encode_meta[pos]
                    upsert_items.append((cid, digest, vec, source))
                self._disk_reencoded += len(upsert_items)

            if self._persistent_cache is not None and signature is not None:
                prune_ids = (
                    {c.candidate_id for c in candidates} if prune_persistent else None
                )
                report = self._persistent_cache.upsert_many(
                    signature,
                    upsert_items,
                    prune_to_ids=prune_ids,
                    persist=True,
                )
                with self._cache_lock:
                    self._disk_updates += report.updated
                    self._disk_pruned += report.pruned
        elif prune_persistent and self._persistent_cache is not None and signature is not None:
            active_ids = {c.candidate_id for c in candidates}
            pruned = self.prune_persistent_cache(active_ids)
            _ = pruned

        return results

    def _build_result(
        self,
        raw_cos: float,
        *,
        method: str = "c2_e5_semantic_embedding",
        extra_warnings: list[str] | None = None,
    ) -> SemanticSimilarityResult:
        raw_rounded = round(max(-1.0, min(1.0, float(raw_cos))), 6)
        mapped_score, cal_warnings = map_cosine_to_score(
            raw_rounded,
            mode=self.score_mode,
            cal_min=self.calibration_min,
            cal_max=self.calibration_max,
        )
        warnings = list(extra_warnings or [])
        warnings.extend(cal_warnings)
        status = ComponentStatus.AVAILABLE if mapped_score is not None else ComponentStatus.UNAVAILABLE
        return SemanticSimilarityResult(
            semantic_cosine_raw=raw_rounded,
            semantic_score=mapped_score,
            lexical_fallback_score=None,
            status=status,
            method=method,
            calibration_mode=self.score_mode,
            provider_name=self.provider_name,
            model_name=self.model_name,
            is_semantic=True,
            cosine_similarity=raw_rounded,
            warnings=warnings,
        )

    def _unavailable(self, reason: str) -> SemanticSimilarityResult:
        return SemanticSimilarityResult(
            semantic_cosine_raw=None,
            semantic_score=None,
            lexical_fallback_score=None,
            status=ComponentStatus.UNAVAILABLE,
            method="c2_e5_unavailable",
            calibration_mode=self.score_mode,
            provider_name=self.provider_name,
            model_name=self.model_name,
            is_semantic=False,
            cosine_similarity=None,
            warnings=[reason],
        )

    def compute_similarity(
        self, candidate: CandidateProfile, job: JobOfferProfile
    ) -> SemanticSimilarityResult:
        return self.compute_batch_similarity([candidate], job)[0]

    def compute_batch_similarity(
        self, candidates: Sequence[CandidateProfile], job: JobOfferProfile
    ) -> list[SemanticSimilarityResult]:
        if not candidates:
            return []

        try:
            engine = self._get_engine()
        except Exception as exc:
            msg = (
                f"C2 shared E5 engine could not be initialized ({type(exc).__name__}: {exc}). "
                "No substitute embedding model was used."
            )
            return [self._unavailable(msg) for _ in candidates]

        try:
            job_vec = self._get_job_vector(job, engine)
        except Exception as exc:
            msg = f"C2 E5 encode_queries failed ({type(exc).__name__}: {exc})."
            return [self._unavailable(msg) for _ in candidates]

        if job_vec is None:
            return [
                self._unavailable("Job offer text is empty; C2 E5 embedding skipped.")
                for _ in candidates
            ]

        try:
            cand_vecs = self._get_candidate_vectors(candidates, engine)
        except Exception as exc:
            msg = f"C2 E5 encode_passages failed ({type(exc).__name__}: {exc})."
            return [self._unavailable(msg) for _ in candidates]

        # Vectorized batch cosine when all available candidate vectors share job_vec shape.
        valid_indices = [
            i
            for i, vec in enumerate(cand_vecs)
            if vec is not None
            and vec.shape == job_vec.shape
            and bool(np.all(np.isfinite(vec)))
        ]
        job_valid = bool(job_vec.size > 0 and np.all(np.isfinite(job_vec)))
        vec_cos_map: dict[int, float] = {}
        if valid_indices and job_valid:
            job_norm = float(np.linalg.norm(job_vec))
            if job_norm > 0.0:
                matrix = np.vstack([cand_vecs[i] for i in valid_indices]).astype(np.float32, copy=False)
                row_norms = np.linalg.norm(matrix, axis=1)
                dots = matrix @ job_vec.astype(np.float32, copy=False)
                safe_denoms = np.where(row_norms > 0.0, row_norms * job_norm, 1.0)
                sims = np.where(row_norms > 0.0, dots / safe_denoms, 0.0)
                for pos, orig_idx in enumerate(valid_indices):
                    vec_cos_map[orig_idx] = float(sims[pos])

        results: list[SemanticSimilarityResult] = []
        for idx, (cand, cand_vec) in enumerate(zip(candidates, cand_vecs, strict=True)):
            if cand_vec is None:
                results.append(
                    self._unavailable(
                        "Candidate text is empty; C2 E5 embedding skipped."
                    )
                )
                continue
            try:
                raw_cos = (
                    vec_cos_map[idx]
                    if idx in vec_cos_map
                    else _compute_vector_cosine(cand_vec, job_vec)
                )
                method = (
                    "c2_e5_semantic_precomputed"
                    if (cand.embedding is not None and job.embedding is not None)
                    else "c2_e5_semantic_embedding"
                )
                results.append(self._build_result(raw_cos, method=method))
            except ValueError as exc:
                results.append(self._unavailable(f"Invalid E5 vector comparison: {exc}"))
        return results


class TeamMember2EmbeddingAdapter(EmbeddingProvider):
    """Generic adapter wrapping any Team Member 2 callable returning (N, dim) vectors."""

    def __init__(
        self,
        encode_fn: Callable[[list[str]], Any] | None = None,
        model_name: str = "team2-external-encoder",
        provider_name: str = "team2_embedding_adapter",
        embedding_dim: int | None = None,
        score_mode: str = "raw_cosine_0_100",
        calibration_min: float | None = None,
        calibration_max: float | None = None,
    ) -> None:
        self._encode_fn = encode_fn
        self.model_name = model_name
        self.provider_name = provider_name
        self.embedding_dim = embedding_dim
        self.score_mode = score_mode
        self.calibration_min = calibration_min
        self.calibration_max = calibration_max
        self.is_semantic = True

    def _validate_dim(self, vec: np.ndarray) -> None:
        if self.embedding_dim is not None and vec.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dim {self.embedding_dim}, got {vec.shape[-1]}."
            )

    def _result_from_cos(self, cos: float, method: str) -> SemanticSimilarityResult:
        raw_rounded = round(max(-1.0, min(1.0, float(cos))), 6)
        mapped, cal_warnings = map_cosine_to_score(
            raw_rounded,
            mode=self.score_mode,
            cal_min=self.calibration_min,
            cal_max=self.calibration_max,
        )
        return SemanticSimilarityResult(
            semantic_cosine_raw=raw_rounded,
            semantic_score=mapped,
            lexical_fallback_score=None,
            status=ComponentStatus.AVAILABLE if mapped is not None else ComponentStatus.UNAVAILABLE,
            method=method,
            calibration_mode=self.score_mode,
            provider_name=self.provider_name,
            model_name=self.model_name,
            is_semantic=True,
            cosine_similarity=raw_rounded,
            warnings=cal_warnings,
        )

    def compute_similarity(
        self, candidate: CandidateProfile, job: JobOfferProfile
    ) -> SemanticSimilarityResult:
        if candidate.embedding is not None and job.embedding is not None:
            try:
                cand_vec = np.asarray(candidate.embedding, dtype=np.float64)
                job_vec = np.asarray(job.embedding, dtype=np.float64)
                self._validate_dim(cand_vec)
                self._validate_dim(job_vec)
                cos = _compute_vector_cosine(cand_vec, job_vec)
                return self._result_from_cos(cos, "semantic_embedding_precomputed")
            except ValueError as exc:
                return SemanticSimilarityResult(
                    semantic_cosine_raw=None,
                    semantic_score=None,
                    lexical_fallback_score=None,
                    status=ComponentStatus.UNAVAILABLE,
                    method="semantic_embedding_error",
                    calibration_mode=self.score_mode,
                    provider_name=self.provider_name,
                    model_name=self.model_name,
                    is_semantic=True,
                    warnings=[f"Invalid precomputed embeddings: {exc}"],
                )

        if self._encode_fn is None:
            return SemanticSimilarityResult(
                semantic_cosine_raw=None,
                semantic_score=None,
                lexical_fallback_score=None,
                status=ComponentStatus.UNAVAILABLE,
                method="unavailable",
                calibration_mode=self.score_mode,
                provider_name=self.provider_name,
                model_name=self.model_name,
                is_semantic=False,
                warnings=[
                    "TeamMember2EmbeddingAdapter has no encode_fn and precomputed "
                    "embeddings are missing."
                ],
            )

        cand_text = candidate.build_profile_text()
        job_text = job.build_job_text()
        if not cand_text or not job_text:
            return SemanticSimilarityResult(
                semantic_cosine_raw=None,
                semantic_score=None,
                lexical_fallback_score=None,
                status=ComponentStatus.UNAVAILABLE,
                method="unavailable",
                calibration_mode=self.score_mode,
                provider_name=self.provider_name,
                model_name=self.model_name,
                is_semantic=True,
                warnings=[
                    "Cannot compute semantic embedding similarity because candidate "
                    "or job text is empty."
                ],
            )

        try:
            vectors = np.asarray(self._encode_fn([cand_text, job_text]), dtype=np.float64)
            if vectors.ndim != 2 or vectors.shape[0] != 2:
                raise ValueError(
                    f"encode_fn must return shape (2, dim), got {vectors.shape}."
                )
            self._validate_dim(vectors)
            cos = _compute_vector_cosine(vectors[0], vectors[1])
            return self._result_from_cos(cos, "semantic_embedding")
        except Exception as exc:
            return SemanticSimilarityResult(
                semantic_cosine_raw=None,
                semantic_score=None,
                lexical_fallback_score=None,
                status=ComponentStatus.UNAVAILABLE,
                method="semantic_embedding_error",
                calibration_mode=self.score_mode,
                provider_name=self.provider_name,
                model_name=self.model_name,
                is_semantic=True,
                warnings=[f"Embedding encoder failed: {exc}"],
            )

    def compute_batch_similarity(
        self, candidates: Sequence[CandidateProfile], job: JobOfferProfile
    ) -> list[SemanticSimilarityResult]:
        if not candidates:
            return []
        if self._encode_fn is not None and any(
            c.embedding is None or job.embedding is None for c in candidates
        ):
            job_text = job.build_job_text()
            if not job_text:
                return [self.compute_similarity(c, job) for c in candidates]
            texts = [job_text] + [c.build_profile_text() for c in candidates]
            non_empty_indices = [i for i, t in enumerate(texts) if t]
            try:
                encoded = np.asarray(
                    self._encode_fn([texts[i] for i in non_empty_indices]),
                    dtype=np.float64,
                )
                self._validate_dim(encoded)
                vec_map = {idx: encoded[pos] for pos, idx in enumerate(non_empty_indices)}
                job_vec = vec_map.get(0)
                results: list[SemanticSimilarityResult] = []
                for idx, cand in enumerate(candidates, start=1):
                    cand_vec = vec_map.get(idx)
                    if job_vec is None or cand_vec is None:
                        results.append(self.compute_similarity(cand, job))
                        continue
                    cos = _compute_vector_cosine(cand_vec, job_vec)
                    results.append(self._result_from_cos(cos, "semantic_embedding"))
                return results
            except Exception:
                pass
        return [self.compute_similarity(c, job) for c in candidates]


class TfIdfLexicalFallbackProvider(EmbeddingProvider):
    """Clearly labeled NON-semantic lexical fallback using TF-IDF cosine similarity.

    Always leaves `semantic_score=None` and `semantic_cosine_raw=None`, writing
    the score exclusively into `lexical_fallback_score` with an explicit warning.
    """

    provider_name = "tfidf_lexical_fallback"
    model_name = "sklearn-tfidf-unigram-bigram"
    is_semantic = False

    _WARNING_MSG = (
        "Using lexical TF-IDF fallback (lexical_fallback_score, NOT true semantic similarity)."
    )

    def __init__(self) -> None:
        self._vectorizer_kwargs: dict[str, Any] = {
            "lowercase": True,
            "stop_words": "english",
            "ngram_range": (1, 2),
            "sublinear_tf": True,
            "token_pattern": r"(?u)\b[A-Za-z0-9][A-Za-z0-9+#.\-]*\b",
        }

    def compute_similarity(
        self, candidate: CandidateProfile, job: JobOfferProfile
    ) -> SemanticSimilarityResult:
        if candidate.embedding is not None and job.embedding is not None:
            return TeamMember2EmbeddingAdapter().compute_similarity(candidate, job)

        cand_text = candidate.build_profile_text()
        job_text = job.build_job_text()
        if not cand_text or not job_text:
            return SemanticSimilarityResult(
                semantic_cosine_raw=None,
                semantic_score=None,
                lexical_fallback_score=None,
                status=ComponentStatus.UNAVAILABLE,
                method="unavailable",
                calibration_mode="none",
                provider_name=self.provider_name,
                model_name=self.model_name,
                is_semantic=False,
                warnings=[
                    self._WARNING_MSG,
                    "Candidate or job text is empty; lexical fallback could not be computed.",
                ],
            )

        try:
            vectorizer = TfidfVectorizer(**self._vectorizer_kwargs)
            matrix = vectorizer.fit_transform([cand_text, job_text])
            cos = float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
        except ValueError:
            cos = 0.0

        return SemanticSimilarityResult(
            semantic_cosine_raw=None,
            semantic_score=None,
            lexical_fallback_score=cosine_to_percentage(cos),
            status=ComponentStatus.FALLBACK,
            method="lexical_tfidf_fallback",
            calibration_mode="none",
            provider_name=self.provider_name,
            model_name=self.model_name,
            is_semantic=False,
            cosine_similarity=round(cos, 6),
            warnings=[self._WARNING_MSG],
        )

    def compute_batch_similarity(
        self, candidates: Sequence[CandidateProfile], job: JobOfferProfile
    ) -> list[SemanticSimilarityResult]:
        if not candidates:
            return []
        job_text = job.build_job_text()
        if not job_text:
            return [self.compute_similarity(c, job) for c in candidates]

        cand_texts = [c.build_profile_text() for c in candidates]
        all_texts = [job_text] + cand_texts
        non_empty_indices = [i for i, t in enumerate(all_texts) if t]

        if 0 not in non_empty_indices or len(non_empty_indices) < 2:
            return [self.compute_similarity(c, job) for c in candidates]

        try:
            vectorizer = TfidfVectorizer(**self._vectorizer_kwargs)
            matrix = vectorizer.fit_transform([all_texts[i] for i in non_empty_indices])
            pos_map = {orig_idx: pos for pos, orig_idx in enumerate(non_empty_indices)}
            job_vec = matrix[pos_map[0] : pos_map[0] + 1]
            sims = cosine_similarity(matrix, job_vec).ravel()
        except ValueError:
            return [self.compute_similarity(c, job) for c in candidates]

        results: list[SemanticSimilarityResult] = []
        for idx, cand in enumerate(candidates, start=1):
            if cand.embedding is not None and job.embedding is not None:
                results.append(TeamMember2EmbeddingAdapter().compute_similarity(cand, job))
                continue
            pos = pos_map.get(idx)
            if pos is None:
                results.append(
                    SemanticSimilarityResult(
                        semantic_cosine_raw=None,
                        semantic_score=None,
                        lexical_fallback_score=None,
                        status=ComponentStatus.UNAVAILABLE,
                        method="unavailable",
                        calibration_mode="none",
                        provider_name=self.provider_name,
                        model_name=self.model_name,
                        is_semantic=False,
                        warnings=[self._WARNING_MSG, "Candidate text is empty."],
                    )
                )
                continue
            cos = float(sims[pos])
            results.append(
                SemanticSimilarityResult(
                    semantic_cosine_raw=None,
                    semantic_score=None,
                    lexical_fallback_score=cosine_to_percentage(cos),
                    status=ComponentStatus.FALLBACK,
                    method="lexical_tfidf_fallback",
                    calibration_mode="none",
                    provider_name=self.provider_name,
                    model_name=self.model_name,
                    is_semantic=False,
                    cosine_similarity=round(cos, 6),
                    warnings=[self._WARNING_MSG],
                )
            )
        return results


_SHARED_C2_LOCK = threading.Lock()
_SHARED_C2_PROVIDERS: dict[tuple[str, float | None, float | None], C2E5EmbeddingProvider] = {}


def get_shared_c2_provider(
    *,
    score_mode: str = "raw_cosine_0_100",
    calibration_min: float | None = None,
    calibration_max: float | None = None,
    persist_dir: str | Path | None = None,
    enable_persistent_cache: bool = True,
) -> C2E5EmbeddingProvider:
    """Return a cached process-wide C2E5EmbeddingProvider with optional persistent disk cache."""
    resolved_persist: str | None = None
    if enable_persistent_cache:
        if persist_dir is not None:
            resolved_persist = str(Path(persist_dir).resolve())
        else:
            env_dir = os.getenv("TALENTFLOW_MATCHING_CACHE_DIR", "").strip()
            resolved_persist = str(Path(env_dir).resolve() if env_dir else DEFAULT_CACHE_DIR)
    key = (score_mode, calibration_min, calibration_max, resolved_persist)
    with _SHARED_C2_LOCK:
        provider = _SHARED_C2_PROVIDERS.get(key)
        if provider is None:
            provider = C2E5EmbeddingProvider(
                score_mode=score_mode,
                calibration_min=calibration_min,
                calibration_max=calibration_max,
                persist_dir=resolved_persist,
            )
            _SHARED_C2_PROVIDERS[key] = provider
        return provider
