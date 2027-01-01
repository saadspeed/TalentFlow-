"""FastAPI router for Module 5: Candidate Recommendations and Ranking.

Endpoints:
    GET /api/recommendations/{job_id}?top_k=10
    GET /api/recommendations/{job_id}?limit=10   (C5 / API_CONTRACTS.md alias)
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from psycopg import OperationalError

from src.recommendation.ranker import MAX_TOP_K, JobNotFoundError, recommend_candidates
from src.recommendation.schemas import CandidateSource, RecommendationResponse

router = APIRouter(prefix="/api/recommendations", tags=["Recommendations"])


def resolve_effective_top_k(top_k: int | None, limit: int | None, default: int = 10) -> int:
    """Deterministically resolve `top_k` and its C5 alias `limit`.

    - Neither provided -> default (10).
    - Only one provided -> use that value.
    - Both provided with identical values -> use that value.
    - Both provided with conflicting values -> raise ValueError (mapped to HTTP 422).
    """
    if top_k is not None and limit is not None and top_k != limit:
        raise ValueError(
            f"Conflicting parameters: top_k={top_k} and limit={limit}. "
            "Provide only one or identical values."
        )
    if top_k is not None:
        return top_k
    if limit is not None:
        return limit
    return default


@router.get("/{job_id}", response_model=RecommendationResponse)
def get_job_recommendations(
    job_id: str,
    top_k: int | None = Query(default=None, ge=1, le=MAX_TOP_K),
    limit: int | None = Query(
        default=None,
        ge=1,
        le=MAX_TOP_K,
        description="Optional alias for `top_k` (C5 / API_CONTRACTS.md compatibility).",
    ),
    offset: int = Query(default=0, ge=0),
    source: CandidateSource = Query(
        default=CandidateSource.REAL,
        description="Candidate pool: 'real' (PostgreSQL/C3), 'synthetic' (Parquet), or 'both'.",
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
        effective_top_k = resolve_effective_top_k(top_k, limit, default=10)
        return recommend_candidates(
            job_id=job_id,
            top_k=effective_top_k,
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
