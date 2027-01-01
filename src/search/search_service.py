"""Service principal de recherche intelligente NLP (BM25 + E5 + FAISS + Fusion).

Expose :
- `CandidateSearchService` : orchestration complète avec modes `bm25`, `semantic`, `hybrid`.
- `search_candidates(query, filters=None, top_k=10)` : fonction obligatoire du Contrat C.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Literal

from src.search.bm25_engine import BM25SearchEngine
from src.search.config import DEFAULT_CONFIG, SearchConfig
from src.search.data_loader import load_candidates
from src.search.embedding_engine import E5EmbeddingEngine, get_shared_embedding_engine
from src.search.explanation import build_match_explanation
from src.search.faiss_index import FAISSIndexManager
from src.search.filters import filter_candidate_ids, parse_filters
from src.search.fusion import FusedScore, fuse_results, normalize_score_map
from src.search.schemas import (
    CandidateProfile,
    ContractCResultItem,
    ContractCSearchResponse,
    DetailedSearchResponse,
    DetailedSearchResultItem,
    SearchFilters,
)

logger = logging.getLogger(__name__)


class SearchIndexUnavailableError(RuntimeError):
    """Levée lorsque l'index vectoriel FAISS requis n'est pas disponible."""


class SearchModelUnavailableError(RuntimeError):
    """Levée lorsque le modèle d'embeddings E5 ne peut pas être chargé."""


class CandidateSearchService:
    """Service orchestrant recherche lexicale, sémantique et hybride."""

    def __init__(
        self,
        *,
        candidates: list[CandidateProfile] | None = None,
        bm25_engine: BM25SearchEngine | None = None,
        embedding_engine: E5EmbeddingEngine | None = None,
        faiss_manager: FAISSIndexManager | None = None,
        config: SearchConfig = DEFAULT_CONFIG,
        auto_load_faiss: bool = True,
    ) -> None:
        self.config = config
        self._candidates: list[CandidateProfile] = (
            list(candidates) if candidates is not None else load_candidates(config=config)
        )
        self._candidates_by_id: dict[str, CandidateProfile] = {
            c.candidate_id: c for c in self._candidates
        }
        self.bm25_engine = bm25_engine or BM25SearchEngine(
            self._candidates,
            k1=config.bm25_k1,
            b=config.bm25_b,
            config=config,
        )
        self.embedding_engine = embedding_engine or get_shared_embedding_engine(config)
        self.faiss_manager = faiss_manager or FAISSIndexManager(
            dimension=config.embedding_dim,
            config=config,
        )
        self._faiss_loaded = self.faiss_manager.index is not None

        if auto_load_faiss and not self._faiss_loaded:
            self._try_load_faiss()

    def _try_load_faiss(self) -> bool:
        try:
            from src.search.data_loader import dataset_fingerprint

            fp = dataset_fingerprint(self._candidates)
            self.faiss_manager.load(
                self.config.models_dir,
                expected_model_name=self.config.embedding_model_name,
                expected_corpus_sha256=fp["corpus_sha256"],
                strict=True,
            )
            stale, reasons = self.faiss_manager.is_stale(
                expected_model_name=self.config.embedding_model_name,
                expected_dim=self.config.embedding_dim,
                expected_num_candidates=fp["num_candidates"],
                expected_corpus_sha256=fp["corpus_sha256"],
            )
            if stale:
                logger.error(
                    "Index FAISS refusé car obsolète : %s "
                    "Reconstruisez avec `python -m scripts.search.build_index`.",
                    " | ".join(reasons),
                )
                self._faiss_loaded = False
                return False
            self._faiss_loaded = True
            return True
        except FileNotFoundError as exc:
            logger.warning("Index FAISS non encore construit : %s", exc)
            self._faiss_loaded = False
            return False
        except Exception as exc:
            logger.error("Erreur lors du chargement de l'index FAISS : %s", exc)
            self._faiss_loaded = False
            return False

    @property
    def num_candidates(self) -> int:
        return len(self._candidates)

    @property
    def faiss_ready(self) -> bool:
        return self._faiss_loaded and self.faiss_manager.index is not None

    def get_candidate(self, candidate_id: str) -> CandidateProfile | None:
        return self._candidates_by_id.get(candidate_id)

    def _ensure_semantic_ready(self) -> None:
        if not self.faiss_ready:
            if not self._try_load_faiss():
                raise SearchIndexUnavailableError(
                    "Index FAISS indisponible. Exécutez `python -m scripts.search.build_index`."
                )
        try:
            self.embedding_engine.load_model()
        except Exception as exc:
            raise SearchModelUnavailableError(
                f"Modèle d'embeddings {self.config.embedding_model_name} indisponible : {exc}"
            ) from exc

    def search_detailed(
        self,
        query: str,
        *,
        filters: SearchFilters | dict[str, Any] | None = None,
        top_k: int = DEFAULT_CONFIG.default_top_k,
        mode: Literal["bm25", "semantic", "hybrid"] = "hybrid",
        alpha: float | None = None,
        fusion_method: Literal["weighted", "rrf"] | None = None,
        allow_bm25_fallback: bool = False,
    ) -> DetailedSearchResponse:
        """Exécute une recherche complète et retourne les scores détaillés et explications."""
        start = time.perf_counter()
        clean_query = str(query or "").strip()
        effective_alpha = self.config.default_alpha if alpha is None else float(alpha)
        effective_fusion: Literal["weighted", "rrf"] = fusion_method or self.config.default_fusion_method  # type: ignore[assignment]

        if not (0.0 <= effective_alpha <= 1.0):
            raise ValueError(f"alpha doit être compris entre 0 et 1, reçu : {effective_alpha}")
        if top_k <= 0:
            raise ValueError("top_k doit être strictement positif.")
        effective_top_k = min(int(top_k), self.config.max_top_k)

        if not clean_query:
            return DetailedSearchResponse(
                query="",
                mode=mode,
                fusion_method=effective_fusion,
                alpha=effective_alpha,
                total=0,
                results=[],
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        parsed_filters = parse_filters(filters)
        allowed_ids = filter_candidate_ids(self._candidates, parsed_filters)
        if allowed_ids is not None and len(allowed_ids) == 0:
            return DetailedSearchResponse(
                query=clean_query,
                mode=mode,
                fusion_method=effective_fusion,
                alpha=effective_alpha,
                total=0,
                results=[],
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        pool_k = max(
            effective_top_k * self.config.retrieval_multiplier,
            self.config.min_retrieval_candidates,
        )

        effective_mode = mode
        bm25_hits: list[tuple[str, float]] = []
        semantic_hits: list[tuple[str, float]] = []
        fused_scores: list[FusedScore] = []

        if effective_mode in ("bm25", "hybrid"):
            bm25_hits = self.bm25_engine.search(
                clean_query,
                top_k=pool_k if effective_mode == "hybrid" else effective_top_k,
                category=parsed_filters.category,
                allowed_candidate_ids=allowed_ids,
            )

        if effective_mode in ("semantic", "hybrid"):
            try:
                self._ensure_semantic_ready()
                q_emb = self.embedding_engine.encode_queries(clean_query)
                semantic_hits = self.faiss_manager.search(
                    q_emb,
                    top_k=pool_k if effective_mode == "hybrid" else effective_top_k,
                    category=parsed_filters.category,
                    allowed_candidate_ids=allowed_ids,
                )
            except (SearchIndexUnavailableError, SearchModelUnavailableError):
                if allow_bm25_fallback and effective_mode == "hybrid":
                    logger.warning("Repli automatique vers BM25 car la composante sémantique est indisponible.")
                    effective_mode = "bm25"
                    bm25_hits = bm25_hits[:effective_top_k]
                else:
                    raise

        if effective_mode == "bm25":
            bm25_norm = normalize_score_map(dict(bm25_hits))
            fused_scores = [
                FusedScore(
                    candidate_id=cid,
                    score=float(bm25_norm.get(cid, 0.0)),
                    bm25_score=float(raw),
                    semantic_score=0.0,
                    bm25_score_normalized=float(bm25_norm.get(cid, 0.0)),
                    semantic_score_normalized=0.0,
                )
                for cid, raw in bm25_hits[:effective_top_k]
            ]
        elif effective_mode == "semantic":
            fused_scores = [
                FusedScore(
                    candidate_id=cid,
                    score=float(max(0.0, min(1.0, raw))),
                    bm25_score=0.0,
                    semantic_score=float(raw),
                    bm25_score_normalized=0.0,
                    semantic_score_normalized=float(max(0.0, min(1.0, raw))),
                )
                for cid, raw in semantic_hits[:effective_top_k]
            ]
        else:
            fused_scores = fuse_results(
                bm25_hits,
                semantic_hits,
                method=effective_fusion,
                alpha=effective_alpha,
                rrf_k=self.config.rrf_k,
                top_k=effective_top_k,
            )

        # Déduplication de sécurité + enrichissement des explications
        seen_ids: set[str] = set()
        detailed_items: list[DetailedSearchResultItem] = []
        for item in fused_scores:
            if item.candidate_id in seen_ids:
                continue
            seen_ids.add(item.candidate_id)
            cand = self._candidates_by_id.get(item.candidate_id)
            if cand is None:
                continue
            explanation, matched_terms, matched_skills = build_match_explanation(
                clean_query,
                cand,
                bm25_score_normalized=item.bm25_score_normalized,
                semantic_score_normalized=item.semantic_score_normalized,
                mode=effective_mode,
            )
            detailed_items.append(
                DetailedSearchResultItem(
                    candidate_id=cand.candidate_id,
                    category=cand.category,
                    score=round(float(item.score), 6),
                    bm25_score=round(float(item.bm25_score), 6),
                    semantic_score=round(float(item.semantic_score), 6),
                    bm25_score_normalized=round(float(item.bm25_score_normalized), 6),
                    semantic_score_normalized=round(float(item.semantic_score_normalized), 6),
                    matched_terms=matched_terms,
                    matched_skills=matched_skills,
                    explanation=explanation,
                    rank=len(detailed_items) + 1,
                    skills=cand.skills,
                    years_experience=cand.years_experience,
                    education=cand.education,
                    job_titles=cand.job_titles,
                )
            )
            if len(detailed_items) >= effective_top_k:
                break

        latency_ms = (time.perf_counter() - start) * 1000.0
        return DetailedSearchResponse(
            query=clean_query,
            mode=effective_mode,  # type: ignore[arg-type]
            fusion_method=effective_fusion,
            alpha=effective_alpha,
            total=len(detailed_items),
            results=detailed_items,
            latency_ms=latency_ms,
        )

    def search_contract_c(
        self,
        query: str,
        *,
        filters: SearchFilters | dict[str, Any] | None = None,
        top_k: int = DEFAULT_CONFIG.default_top_k,
        mode: Literal["bm25", "semantic", "hybrid"] = "hybrid",
        alpha: float | None = None,
    ) -> dict[str, Any]:
        """Retourne strictement le Contrat C de l'équipe."""
        detailed = self.search_detailed(
            query,
            filters=filters,
            top_k=top_k,
            mode=mode,
            alpha=alpha,
            allow_bm25_fallback=True,
        )
        response = ContractCSearchResponse(
            query=detailed.query,
            results=[
                ContractCResultItem(candidate_id=item.candidate_id, score=round(item.score, 4))
                for item in detailed.results
            ],
        )
        return response.model_dump()


# Singleton paresseux pour la fonction globale `search_candidates` et le router FastAPI
_DEFAULT_SERVICE: CandidateSearchService | None = None


def get_search_service(
    *,
    config: SearchConfig = DEFAULT_CONFIG,
    reset: bool = False,
) -> CandidateSearchService:
    """Retourne le service de recherche par défaut (initialisé une seule fois)."""
    global _DEFAULT_SERVICE
    if _DEFAULT_SERVICE is None or reset:
        _DEFAULT_SERVICE = CandidateSearchService(config=config)
    return _DEFAULT_SERVICE


def search_candidates(
    query: str,
    filters: dict[str, Any] | SearchFilters | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Fonction principale obligatoire du module 2 (Contrat C).

    Exemple :
        >>> from src.search import search_candidates
        >>> search_candidates(query="Développeur Python avec SQL", filters=None, top_k=5)
        {"query": "Développeur Python avec SQL", "results": [{"candidate_id": "...", "score": 0.91}, ...]}
    """
    service = get_search_service()
    return service.search_contract_c(query=query, filters=filters, top_k=top_k)
