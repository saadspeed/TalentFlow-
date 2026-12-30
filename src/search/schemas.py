"""Schémas Pydantic et structures de données du module de recherche.

Assure la compatibilité avec :
- Le Contrat C interne (`search_candidates`) : `{"query": ..., "results": [{"candidate_id": ..., "score": ...}]}`
- Le contrat Frontend (`POST /api/search`) défini dans `frontend/API_CONTRACTS.md`
- Les profils enrichis du camarade 3 (`skills`, `years_experience`, `education`, `job_titles`)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class CandidateProfile(BaseModel):
    """Représentation d'un candidat pour l'indexation et les filtres structurés.

    Les attributs structurés issus du module 3 (Yassir) sont optionnels et
    restent à `None` ou liste vide lorsqu'ils ne sont pas encore disponibles.
    """

    candidate_id: str
    category: str | None = None
    resume_text: str = ""
    source_dataset: str | None = None
    source_id: str | None = None
    # Champs compatibles module 3 (jamais inventés s'ils sont absents)
    skills: list[str] = Field(default_factory=list)
    years_experience: float | None = None
    education: list[str] = Field(default_factory=list)
    job_titles: list[str] = Field(default_factory=list)


class SearchFilters(BaseModel):
    """Filtres structurés supportés par le moteur de recherche."""

    category: str | None = None
    skills: list[str] | None = None
    min_years_experience: float | None = Field(default=None, ge=0)
    education: str | None = None
    job_title: str | None = None

    @field_validator("category", "education", "job_title", mode="before")
    @classmethod
    def _strip_empty_string(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned else None


class ContractCResultItem(BaseModel):
    """Élément minimal conforme au Contrat C de l'équipe."""

    candidate_id: str
    score: float


class ContractCSearchResponse(BaseModel):
    """Réponse conforme au Contrat C (`search_candidates`)."""

    query: str
    results: list[ContractCResultItem] = Field(default_factory=list)


class DetailedSearchResultItem(BaseModel):
    """Résultat détaillé incluant les scores par composant et l'explication."""

    candidate_id: str
    category: str | None = None
    score: float
    bm25_score: float = 0.0
    semantic_score: float = 0.0
    bm25_score_normalized: float = 0.0
    semantic_score_normalized: float = 0.0
    matched_terms: list[str] = Field(default_factory=list)
    matched_skills: list[str] = Field(default_factory=list)
    explanation: str = ""
    rank: int = 1
    skills: list[str] = Field(default_factory=list)
    years_experience: float | None = None
    education: list[str] = Field(default_factory=list)
    job_titles: list[str] = Field(default_factory=list)


class DetailedSearchResponse(BaseModel):
    """Réponse complète retournée par le service interne."""

    query: str
    mode: Literal["bm25", "semantic", "hybrid"] = "hybrid"
    fusion_method: Literal["weighted", "rrf"] = "weighted"
    alpha: float = 0.85
    total: int = 0
    results: list[DetailedSearchResultItem] = Field(default_factory=list)
    latency_ms: float = 0.0


class SearchAPIRequest(BaseModel):
    """Requête attendue par `POST /api/search`."""

    query: str = Field(..., min_length=1, max_length=1000)
    category: str | None = None
    limit: int = Field(default=10, ge=1, le=100)
    mode: Literal["bm25", "semantic", "hybrid"] = "hybrid"
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    skills: list[str] | None = None
    min_years_experience: float | None = Field(default=None, ge=0)
    education: str | None = None
    job_title: str | None = None

    @field_validator("query")
    @classmethod
    def _validate_non_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("La requête de recherche ne peut pas être vide.")
        return cleaned

    @field_validator("category", "education", "job_title", mode="before")
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned else None


class FrontendSearchResultItem(BaseModel):
    """Format attendu par `frontend/src/pages/Search.jsx` (`relevance_score`)."""

    candidate_id: str
    category: str | None = None
    relevance_score: float
    explanation: str
    matched_skills: list[str] = Field(default_factory=list)


class SearchAPIResponse(BaseModel):
    """Réponse JSON de `POST /api/search` conforme au contrat Frontend."""

    query: str
    total: int
    results: list[FrontendSearchResultItem] = Field(default_factory=list)
