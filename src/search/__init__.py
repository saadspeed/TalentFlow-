"""Module 2 — Moteur de recherche intelligente NLP (TalentFlow AI).

Expose l'interface publique `search_candidates()` conforme au Contrat C de l'équipe,
ainsi que les composants réutilisables (BM25, encodeur E5 partagé, FAISS, fusion hybride).
"""

from src.search.bm25_engine import BM25SearchEngine
from src.search.config import DEFAULT_CONFIG, SearchConfig
from src.search.embedding_engine import E5EmbeddingEngine, get_shared_embedding_engine
from src.search.faiss_index import FAISSIndexManager
from src.search.fusion import fuse_results, fuse_rrf, fuse_weighted
from src.search.search_service import (
    CandidateSearchService,
    SearchIndexUnavailableError,
    SearchModelUnavailableError,
    get_search_service,
    search_candidates,
)

__all__ = [
    "BM25SearchEngine",
    "CandidateSearchService",
    "DEFAULT_CONFIG",
    "E5EmbeddingEngine",
    "FAISSIndexManager",
    "SearchConfig",
    "SearchIndexUnavailableError",
    "SearchModelUnavailableError",
    "fuse_results",
    "fuse_rrf",
    "fuse_weighted",
    "get_search_service",
    "get_shared_embedding_engine",
    "search_candidates",
]
