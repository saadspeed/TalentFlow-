"""FastAPI router for Module 4: Candidate-Job Matching.

Endpoints:
    POST /api/matching                   (C5 / API_CONTRACTS.md compatibility alias)
    POST /api/matching/compare           (full C4 structured comparison)
    GET  /api/matching/jobs/{job_id}     (read-only JobOfferProfile)
    GET  /api/matching/candidates/{id}   (read-only CandidateProfile)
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
    SkillMatchDetail,
)
from src.recommendation.ranker import (
    JobNotFoundError,
    load_job_from_postgres,
    load_real_candidates_from_postgres,
)

router = APIRouter(prefix="/api/matching", tags=["Matching"])


class CompareMatchRequest(BaseModel):
    """Request payload for comparing full candidate and job profiles."""

    candidate: CandidateProfile
    job: JobOfferProfile
    config: MatchingConfig | None = Field(
        default=None,
        description="Optional override for provisional weights or matching rules.",
    )


class MatchByIdsRequest(BaseModel):
    """Compatibility request payload expected by C5 (`src/assistant/tool_contracts.py`)."""

    candidate_id: str = Field(..., min_length=1)
    job_id: str = Field(..., min_length=1)
    config: MatchingConfig | None = Field(default=None)


class MatchByIdsResponse(BaseModel):
    """Compatibility response aligned with C5 / `frontend/API_CONTRACTS.md`.

    Exposes `score` in [0, 1] alongside `final_score_100` in [0, 100],
    string `matched_skills`, detailed ESCO matches, confirmed `missing_skills`,
    and extraction-uncertain `to_verify_skills`.
    """

    job_id: str
    candidate_id: str
    score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Overall score scaled from [0, 100] to [0, 1] for C5 compatibility.",
    )
    final_score_100: float | None = Field(default=None, ge=0.0, le=100.0)
    semantic_cosine_raw: float | None = Field(default=None, ge=-1.0, le=1.0)
    matched_skills: list[str] = Field(default_factory=list)
    matched_skill_details: list[SkillMatchDetail] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    to_verify_skills: list[str] = Field(default_factory=list)
    explanation: str = ""
    warnings: list[str] = Field(default_factory=list)
    experience_is_estimated: bool = False
    internships_count: int = 0
    formula_version: str = "provisional-v1"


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


@router.post("", response_model=MatchByIdsResponse)
def match_candidate_by_ids(payload: MatchByIdsRequest) -> MatchByIdsResponse:
    """C5-compatible route: fetch real job/candidate by ID and reuse `match_candidate()`."""
    job = get_matching_job_profile(payload.job_id)
    candidate = get_matching_candidate_profile(payload.candidate_id)

    try:
        result = match_candidate(
            candidate=candidate,
            job=job,
            config=payload.config,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    score_0_1 = (
        round(max(0.0, min(1.0, result.final_score / 100.0)), 4)
        if result.final_score is not None
        else None
    )
    matched_labels = [
        detail.job_skill or detail.canonical_label or detail.candidate_skill
        for detail in result.matched_skills
    ]
    return MatchByIdsResponse(
        job_id=result.job_id,
        candidate_id=result.candidate_id,
        score=score_0_1,
        final_score_100=result.final_score,
        semantic_cosine_raw=result.semantic_cosine_raw,
        matched_skills=matched_labels,
        matched_skill_details=result.matched_skills,
        missing_skills=result.missing_skills,
        to_verify_skills=result.to_verify_skills,
        explanation=result.explanation,
        warnings=result.warnings,
        experience_is_estimated=result.experience_is_estimated,
        internships_count=result.internships_count,
        formula_version=result.formula_version,
    )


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
