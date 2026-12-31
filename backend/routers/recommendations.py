"""FastAPI router for Module 5: Candidate Recommendations and Ranking.

Endpoint:
    GET /api/recommendations/{job_id}?top_k=10
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from psycopg import OperationalError

from src.recommendation.ranker import MAX_TOP_K, JobNotFoundError, recommend_candidates
from src.recommendation.schemas import CandidateSource, RecommendationResponse

router = APIRouter(prefix="/api/recommendations", tags=["Recommendations"])


@router.get("/{job_id}", response_model=RecommendationResponse)
def get_job_recommendations(
    job_id: str,
    top_k: int = Query(default=10, ge=1, le=MAX_TOP_K),
    offset: int = Query(default=0, ge=0),
    source: CandidateSource = Query(
        default=CandidateSource.REAL,
        description="Candidate pool: 'real' (PostgreSQL), 'synthetic' (Parquet), or 'both'.",
    ),
    synthetic_limit: int | None = Query(
        default=None,
        ge=1,
        le=10000,
        description="Optional cap on synthetic candidates loaded when source includes synthetic.",
    ),
    min_score: float | None = Query(default=None, ge=0.0, le=100.0),
    exclude_hard_rejected: bool = Query(default=False),
) -> RecommendationResponse:
    """Return top-K ranked candidate recommendations for the specified job offer."""
    try:
        return recommend_candidates(
            job_id=job_id,
            top_k=top_k,
            offset=offset,
            source=source,
            synthetic_limit=synthetic_limit,
            min_score=min_score,
            exclude_hard_rejected=exclude_hard_rejected,
        )
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OperationalError as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
