"""Module 5: Candidate Recommendations and Ranking public interface."""

from src.recommendation.ranker import (
    MAX_TOP_K,
    JobNotFoundError,
    RecommendationService,
    load_job_from_postgres,
    load_real_candidates_from_postgres,
    recommend_candidates,
)
from src.recommendation.schemas import (
    CandidateSource,
    RecommendationItem,
    RecommendationResponse,
)

__all__ = [
    "MAX_TOP_K",
    "CandidateSource",
    "JobNotFoundError",
    "RecommendationItem",
    "RecommendationResponse",
    "RecommendationService",
    "load_job_from_postgres",
    "load_real_candidates_from_postgres",
    "recommend_candidates",
]
