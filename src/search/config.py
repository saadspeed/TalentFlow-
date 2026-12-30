"""Configuration centralisée du module 2 — Recherche intelligente NLP.

Tous les chemins sont résolus relativement à la racine du dépôt afin de
garantir la compatibilité Windows/Linux et la reproductibilité.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def get_project_root() -> Path:
    """Retourne la racine du dépôt TalentFlow AI."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SearchConfig:
    """Paramètres centralisés pour BM25, E5, FAISS et la recherche hybride."""

    # Racines et fichiers de données
    project_root: Path = field(default_factory=get_project_root)
    resumes_csv_path: Path = field(init=False)
    enriched_profiles_path: Path = field(init=False)

    # Artefacts locaux (non versionnés sur GitHub)
    models_dir: Path = field(init=False)
    faiss_index_path: Path = field(init=False)
    embeddings_path: Path = field(init=False)
    mapping_path: Path = field(init=False)
    metadata_path: Path = field(init=False)

    # Rapports locaux
    reports_dir: Path = field(init=False)

    # Modèle d'embeddings commun de l'équipe
    embedding_model_name: str = "intfloat/multilingual-e5-base"
    embedding_dim: int = 768
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    batch_size: int = 32
    max_seq_length: int = 512
    chunk_max_tokens: int = 448
    chunk_overlap_tokens: int = 64
    local_files_only: bool = False

    # Paramètres BM25Okapi
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # Paramètres de fusion hybride
    # Harmonisé à 0.85 (retenu sur le split validation de benchmark_queries.json ;
    # valeur provisoire à revalider après campagne d'annotation humaine complète).
    default_alpha: float = 0.85
    default_fusion_method: str = "weighted"  # "weighted" ou "rrf"
    rrf_k: int = 60

    # Paramètres de recherche
    default_top_k: int = 10
    max_top_k: int = 100
    retrieval_multiplier: int = 5
    min_retrieval_candidates: int = 50

    # Version interne de l'index (utilisée pour détecter les index obsolètes)
    index_schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        root = Path(self.project_root)
        object.__setattr__(
            self,
            "resumes_csv_path",
            Path(os.getenv("TALENTFLOW_RESUMES_CSV", root / "data" / "processed" / "resumes" / "resumes_clean.csv")),
        )
        object.__setattr__(
            self,
            "enriched_profiles_path",
            Path(os.getenv("TALENTFLOW_ENRICHED_PROFILES", root / "data" / "processed" / "resumes" / "candidates_enriched.json")),
        )
        models_dir = Path(os.getenv("TALENTFLOW_SEARCH_MODELS_DIR", root / "models" / "search"))
        object.__setattr__(self, "models_dir", models_dir)
        object.__setattr__(self, "faiss_index_path", models_dir / "faiss.index")
        object.__setattr__(self, "embeddings_path", models_dir / "embeddings.npy")
        object.__setattr__(self, "mapping_path", models_dir / "mapping.json")
        object.__setattr__(self, "metadata_path", models_dir / "metadata.json")
        object.__setattr__(
            self,
            "reports_dir",
            Path(os.getenv("TALENTFLOW_SEARCH_REPORTS_DIR", root / "reports" / "search")),
        )


DEFAULT_CONFIG = SearchConfig()
