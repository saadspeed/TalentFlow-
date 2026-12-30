"""Router FastAPI du Module 2 — Recherche intelligente NLP.

Ce fichier est autonome et utilise `APIRouter`.
Il ne modifie pas `backend/main.py` : voir `docs/search/INTEGRATION.md` pour
l'enregistrement central :

    from backend.routers.search import router as search_router
    app.include_router(search_router)
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status

from src.search.schemas import (
    DetailedSearchResponse,
    FrontendSearchResultItem,
    SearchAPIRequest,
    SearchAPIResponse,
    SearchFilters,
)
from src.search.search_service import (
    CandidateSearchService,
    SearchIndexUnavailableError,
    SearchModelUnavailableError,
    get_search_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["search"])


def adapt_to_frontend_contract(detailed: DetailedSearchResponse) -> SearchAPIResponse:
    """Adapte la réponse interne vers le contrat `frontend/API_CONTRACTS.md` (`relevance_score`)."""
    items = [
        FrontendSearchResultItem(
            candidate_id=res.candidate_id,
            category=res.category,
            relevance_score=round(float(res.score), 4),
            explanation=res.explanation,
            matched_skills=res.matched_skills,
        )
        for res in detailed.results
    ]
    return SearchAPIResponse(
        query=detailed.query,
        total=len(items),
        results=items,
    )


def _get_service() -> CandidateSearchService:
    """Point d'injection facilement mockable dans les tests."""
    return get_search_service()


@router.post(
    "/api/search",
    response_model=SearchAPIResponse,
    summary="Recherche intelligente hybride de candidats (BM25 + E5 + FAISS)",
)
def search_endpoint(payload: SearchAPIRequest) -> SearchAPIResponse:
    """Recherche les profils les plus pertinents pour une requête en langage naturel."""
    filters = SearchFilters(
        category=payload.category,
        skills=payload.skills,
        min_years_experience=payload.min_years_experience,
        education=payload.education,
        job_title=payload.job_title,
    )

    try:
        service = _get_service()
        detailed = service.search_detailed(
            query=payload.query,
            filters=filters,
            top_k=payload.limit,
            mode=payload.mode,
            alpha=payload.alpha,
        )
        return adapt_to_frontend_contract(detailed)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except (SearchIndexUnavailableError, SearchModelUnavailableError) as exc:
        logger.warning("Service de recherche indisponible : %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except FileNotFoundError as exc:
        logger.error("Données de recherche introuvables : %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Corpus de candidats indisponible.",
        ) from exc
    except Exception as exc:
        logger.exception("Erreur interne lors de la recherche")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Erreur interne du moteur de recherche.",
        ) from exc
