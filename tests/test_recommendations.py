"""Unit tests for Module 5 (Candidate Recommendations and Ranking)."""

from __future__ import annotations

import pytest

from src.matching.engine import MatchingEngine
from src.matching.esco_repository import EscoRepository
from src.matching.schemas import CandidateProfile, JobOfferProfile, MatchingConfig
from src.recommendation.ranker import JobNotFoundError, recommend_candidates
from src.recommendation.schemas import CandidateSource


@pytest.fixture()
def sample_esco() -> EscoRepository:
    return EscoRepository.from_skill_dicts(
        [
            {"skill_id": "s1", "preferred_label": "Python", "skill_groups": ["dev"]},
            {"skill_id": "s2", "preferred_label": "SQL", "skill_groups": ["data"]},
            {"skill_id": "s3", "preferred_label": "Docker", "skill_groups": ["cloud"]},
        ]
    )


@pytest.fixture()
def sample_job() -> JobOfferProfile:
    return JobOfferProfile(
        job_id="job_test_1",
        job_title="Senior Python Engineer",
        required_skills=["Python", "SQL", "Docker"],
        mandatory_requirements=["Python", "Docker"],
        min_years_experience=5,
        seniority="Senior",
        job_description="Senior Python engineer with SQL and Docker skills.",
    )


@pytest.fixture()
def sample_candidates() -> list[CandidateProfile]:
    return [
        CandidateProfile(
            candidate_id="cand_low",
            skills=[],
            years_experience=1,
            seniority="Junior",
            summary="Administrative assistant.",
        ),
        CandidateProfile(
            candidate_id="cand_best",
            skills=["Python", "SQL", "Docker"],
            years_experience=7,
            seniority="Senior",
            summary="Senior Python SQL Docker backend engineer.",
        ),
        CandidateProfile(
            candidate_id="cand_mid",
            skills=["Python", "SQL"],
            years_experience=4,
            seniority="Mid",
            summary="Python and SQL developer.",
        ),
    ]


def test_recommend_ranks_candidates_deterministically(
    sample_esco: EscoRepository,
    sample_job: JobOfferProfile,
    sample_candidates: list[CandidateProfile],
) -> None:
    engine = MatchingEngine(
        config=MatchingConfig(embedding_backend="lexical_fallback"),
        esco_repo=sample_esco,
    )
    resp = recommend_candidates(
        "job_test_1",
        top_k=3,
        engine=engine,
        job_loader=lambda jid: sample_job,
        real_candidate_loader=lambda: sample_candidates,
    )
    assert resp.job_id == "job_test_1"
    assert resp.total_candidates_evaluated == 3
    ids = [r.candidate_id for r in resp.recommendations]
    assert ids == ["cand_best", "cand_mid", "cand_low"]
    assert [r.rank for r in resp.recommendations] == [1, 2, 3]
    assert resp.recommendations[0].final_score >= resp.recommendations[1].final_score >= resp.recommendations[2].final_score


def test_tie_breaking_is_deterministic_by_candidate_id(
    sample_esco: EscoRepository,
    sample_job: JobOfferProfile,
) -> None:
    tied = [
        CandidateProfile(
            candidate_id="cand_z",
            skills=["Python", "SQL", "Docker"],
            years_experience=5,
            seniority="Senior",
            summary="Python SQL Docker engineer",
        ),
        CandidateProfile(
            candidate_id="cand_a",
            skills=["Python", "SQL", "Docker"],
            years_experience=5,
            seniority="Senior",
            summary="Python SQL Docker engineer",
        ),
    ]
    engine = MatchingEngine(
        config=MatchingConfig(embedding_backend="lexical_fallback"),
        esco_repo=sample_esco,
    )
    resp = recommend_candidates(
        "job_test_1",
        top_k=2,
        engine=engine,
        job_loader=lambda jid: sample_job,
        real_candidate_loader=lambda: tied,
    )
    assert [r.candidate_id for r in resp.recommendations] == ["cand_a", "cand_z"]


def test_duplicate_candidates_are_evaluated_once(
    sample_esco: EscoRepository,
    sample_job: JobOfferProfile,
    sample_candidates: list[CandidateProfile],
) -> None:
    dup_pool = sample_candidates + [sample_candidates[1]]
    engine = MatchingEngine(
        config=MatchingConfig(embedding_backend="lexical_fallback"),
        esco_repo=sample_esco,
    )
    resp = recommend_candidates(
        "job_test_1",
        top_k=10,
        engine=engine,
        job_loader=lambda jid: sample_job,
        real_candidate_loader=lambda: dup_pool,
    )
    assert resp.total_candidates_evaluated == 3
    assert any("duplicate candidate_id" in w for w in resp.warnings)


def test_unknown_job_id_raises_not_found(sample_esco: EscoRepository) -> None:
    def missing_job(jid: str) -> JobOfferProfile:
        raise JobNotFoundError(f"Job offer '{jid}' was not found.")

    with pytest.raises(JobNotFoundError):
        recommend_candidates(
            "job_does_not_exist",
            top_k=5,
            engine=MatchingEngine(
            config=MatchingConfig(embedding_backend="lexical_fallback"),
            esco_repo=sample_esco,
        ),
            job_loader=missing_job,
            real_candidate_loader=lambda: [],
        )


@pytest.mark.parametrize("bad_top_k", [0, -1, 500, True, "10"])
def test_invalid_top_k_raises_value_error(bad_top_k: object) -> None:
    with pytest.raises(ValueError):
        recommend_candidates(
            "job_test_1",
            top_k=bad_top_k,  # type: ignore[arg-type]
            job_loader=lambda jid: JobOfferProfile(job_id=jid, job_title="Dev"),
            real_candidate_loader=lambda: [],
        )


def test_empty_candidate_dataset_returns_empty_list(
    sample_esco: EscoRepository,
    sample_job: JobOfferProfile,
) -> None:
    resp = recommend_candidates(
        "job_test_1",
        top_k=10,
        engine=MatchingEngine(
            config=MatchingConfig(embedding_backend="lexical_fallback"),
            esco_repo=sample_esco,
        ),
        job_loader=lambda jid: sample_job,
        real_candidate_loader=lambda: [],
    )
    assert resp.total_candidates_evaluated == 0
    assert resp.recommendations == []
    assert any("No eligible candidates" in w for w in resp.warnings)


def test_pagination_offset_and_top_k(
    sample_esco: EscoRepository,
    sample_job: JobOfferProfile,
    sample_candidates: list[CandidateProfile],
) -> None:
    engine = MatchingEngine(
        config=MatchingConfig(embedding_backend="lexical_fallback"),
        esco_repo=sample_esco,
    )
    resp = recommend_candidates(
        "job_test_1",
        top_k=1,
        offset=1,
        engine=engine,
        job_loader=lambda jid: sample_job,
        real_candidate_loader=lambda: sample_candidates,
    )
    assert len(resp.recommendations) == 1
    assert resp.recommendations[0].candidate_id == "cand_mid"
    assert resp.recommendations[0].rank == 2


def test_synthetic_source_recommendations_keep_origin_flags(
    sample_esco: EscoRepository,
    sample_job: JobOfferProfile,
) -> None:
    resp = recommend_candidates(
        "job_test_1",
        top_k=5,
        source=CandidateSource.SYNTHETIC,
        synthetic_limit=50,
        engine=MatchingEngine(
            config=MatchingConfig(embedding_backend="lexical_fallback"),
            esco_repo=sample_esco,
        ),
        job_loader=lambda jid: sample_job,
    )
    assert resp.total_candidates_evaluated == 50
    assert len(resp.recommendations) == 5
    assert all(item.is_synthetic for item in resp.recommendations)
    assert all(item.candidate_id.startswith("synth_") for item in resp.recommendations)
    assert all(item.source_id is not None and not item.source_id.startswith("synth_") for item in resp.recommendations)
