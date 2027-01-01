"""Pydantic schemas for Module 5 (Candidate Recommendations and Ranking)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field

from src.matching.schemas import MatchResult


class CandidateSource(str, Enum):
    """Selectable candidate pools for recommendation requests."""

    REAL = "real"
    SYNTHETIC = "synthetic"
    BOTH = "both"


class RecommendationItem(BaseModel):
    """Single ranked candidate recommendation."""

    rank: int = Field(..., ge=1)
    candidate_id: str
    source_id: str | None = None
    source_dataset: str | None = None
    is_synthetic: bool = False
    category: str | None = None
    role: str | None = None
    seniority: str | None = None
    years_experience: float | None = None
    experience_is_estimated: bool = False
    internships_count: int = 0
    analysis_version: str | None = None
    final_score: float | None = Field(default=None, ge=0.0, le=100.0)
    semantic_cosine_raw: float | None = Field(default=None, ge=-1.0, le=1.0)
    match: MatchResult


class RecommendationResponse(BaseModel):
    """Structured response returned by `recommend_candidates(job_id, top_k)`."""

    job_id: str
    job_title: str
    company_name: str | None = None
    top_k: int = Field(..., ge=1)
    offset: int = Field(default=0, ge=0)
    source: CandidateSource = CandidateSource.REAL
    total_candidates_evaluated: int = Field(..., ge=0)
    total_candidates_eligible: int = Field(..., ge=0)
    recommendations: list[RecommendationItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    formula_version: str = "provisional-v1"
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
