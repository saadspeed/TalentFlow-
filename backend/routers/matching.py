"""FastAPI router for Module 4: Candidate-Job Matching.

Endpoints:
    POST /api/matching/compare
    GET  /api/matching/jobs/{job_id}
    GET  /api/matching/candidates/{candidate_id}
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from psycopg import OperationalError
from pydantic import BaseModel, Field

from src.matching.engine import match_candidate
from src.matching.schemas import (
    CandidateProfile,
    JobOfferProfile,
    MatchResult,
    MatchingConfig,
)
from src.recommendation.ranker import (
    JobNotFoundError,
    load_job_from_postgres,
    load_real_candidates_from_postgres,
)

router = APIRouter(prefix="/api/matching", tags=["Matching"])


class CompareMatchRequest(BaseModel):
    """Request payload for comparing a candidate profile with a job offer."""

    candidate: CandidateProfile
    job: JobOfferProfile
    config: MatchingConfig | None = Field(
        default=None,
        description="Optional override for provisional weights or matching rules.",
    )


@router.get("/jobs/{job_id}", response_model=JobOfferProfile)
def get_matching_job_profile(job_id: str) -> JobOfferProfile:
    """Return the full read-only JobOfferProfile for `POST /api/matching/compare`."""
    try:
        return load_job_from_postgres(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except OperationalError as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc


@router.get("/candidates/{candidate_id}", response_model=CandidateProfile)
def get_matching_candidate_profile(candidate_id: str) -> CandidateProfile:
    """Return the full read-only CandidateProfile (C3 + DB metadata) for comparison."""
    try:
        candidates = load_real_candidates_from_postgres(use_c3=True)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OperationalError as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc

    for candidate in candidates:
        if candidate.candidate_id == candidate_id:
            return candidate
    raise HTTPException(status_code=404, detail=f"Candidate '{candidate_id}' was not found.")


@router.post("/compare", response_model=MatchResult)
def compare_candidate_and_job(payload: CompareMatchRequest) -> MatchResult:
    """Compare a candidate profile against a job offer using Module 4."""
    try:
        return match_candidate(
            candidate=payload.candidate,
            job=payload.job,
            config=payload.config,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
