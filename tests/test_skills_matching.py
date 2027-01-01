"""Unit tests for ESCO-aware skills matching (Module 4)."""

from __future__ import annotations

import pytest

from src.matching.esco_repository import EscoRepository, normalize_skill_text
from src.matching.schemas import (
    CandidateProfile,
    ComponentStatus,
    JobOfferProfile,
    MatchType,
)
from src.matching.skills_matcher import SkillsMatcher


@pytest.fixture()
def mini_esco_repo() -> EscoRepository:
    return EscoRepository.from_skill_dicts(
        [
            {
                "skill_id": "s_python",
                "preferred_label": "Python (computer programming)",
                "alternative_labels": ["Python", "Python 3K"],
                "skill_groups": ["software and applications development and analysis"],
                "occupation_ids": ["occ_swe", "occ_ds"],
            },
            {
                "skill_id": "s_pg",
                "preferred_label": "PostgreSQL",
                "alternative_labels": ["Postgres"],
                "skill_groups": ["database design and administration"],
                "occupation_ids": ["occ_swe"],
            },
            {
                "skill_id": "s_mysql",
                "preferred_label": "MySQL",
                "alternative_labels": [],
                "skill_groups": ["database design and administration"],
                "occupation_ids": ["occ_swe"],
            },
            {
                "skill_id": "s_docker",
                "preferred_label": "Docker",
                "alternative_labels": ["Docker Engine"],
                "skill_groups": ["cloud and infrastructure"],
                "occupation_ids": ["occ_devops"],
            },
            {
                "skill_id": "s_ml",
                "preferred_label": "machine learning",
                "alternative_labels": ["ML", "supervised learning"],
                "skill_groups": ["data science and analytics"],
                "occupation_ids": ["occ_ds"],
            },
        ]
    )


def test_normalize_skill_preserves_tech_tokens() -> None:
    assert normalize_skill_text("  C++  ") == "c++"
    assert normalize_skill_text("C#") == "c#"
    assert normalize_skill_text(".NET Framework") == "net framework"
    assert normalize_skill_text("Node.js") == "node.js"
    assert normalize_skill_text("CI/CD") == "ci/cd"


def test_exact_alias_and_related_skill_matches(mini_esco_repo: EscoRepository) -> None:
    matcher = SkillsMatcher(esco_repo=mini_esco_repo, related_skill_credit=0.5)
    cand = CandidateProfile(
        candidate_id="c1",
        skills=["Python 3K", "MySQL"],  # alias for Python, related to PostgreSQL
    )
    job = JobOfferProfile(
        job_id="j1",
        job_title="Backend Engineer",
        required_skills=["Python (computer programming)", "PostgreSQL", "Docker"],
    )
    res = matcher.match(cand, job)
    assert res.status == ComponentStatus.AVAILABLE
    assert res.alias_matches_count == 1
    assert res.related_matches_count == 1
    assert res.exact_matches_count == 0
    assert res.missing_skills == ["Docker"]
    # (1.0 + 0.5 + 0.0) / 3.0 = 50.0
    assert res.score == pytest.approx(50.0, abs=0.01)

    types_by_job_skill = {m.job_skill: m.match_type for m in res.matched_skills}
    assert types_by_job_skill["Python (computer programming)"] == MatchType.ALIAS
    assert types_by_job_skill["PostgreSQL"] == MatchType.RELATED


def test_duplicate_skills_are_not_double_counted(mini_esco_repo: EscoRepository) -> None:
    matcher = SkillsMatcher(esco_repo=mini_esco_repo)
    cand = CandidateProfile(
        candidate_id="c1",
        skills=["Python", "python", "Python 3K", "Python (computer programming)"],
    )
    job = JobOfferProfile(
        job_id="j1",
        job_title="Python Dev",
        required_skills=["Python", "Python 3K", "PostgreSQL"],
    )
    res = matcher.match(cand, job)
    # Job deduplicates Python/Python 3K -> 2 unique required skills (Python, PostgreSQL).
    assert len(res.matched_skills) == 1
    assert res.missing_skills == ["PostgreSQL"]
    assert res.score == pytest.approx(50.0, abs=0.01)


def test_missing_candidate_skills_scores_zero_when_job_has_skills(mini_esco_repo: EscoRepository) -> None:
    matcher = SkillsMatcher(esco_repo=mini_esco_repo)
    cand = CandidateProfile(candidate_id="c1", skills=[], resume_text=None)
    job = JobOfferProfile(
        job_id="j1",
        job_title="Python Dev",
        required_skills=["Python", "Docker"],
    )
    res = matcher.match(cand, job)
    assert res.status == ComponentStatus.AVAILABLE
    assert res.score == 0.0
    # Empty profile without data cannot confirm absence -> marked 'to_verify', not 'missing'.
    assert res.missing_skills == []
    assert set(res.to_verify_skills) == {"Python", "Docker"}


def test_structured_profile_missing_skill_stays_confirmed_missing(mini_esco_repo: EscoRepository) -> None:
    matcher = SkillsMatcher(esco_repo=mini_esco_repo)
    cand = CandidateProfile(
        candidate_id="c_struct",
        skills=["Python"],
        skills_extraction_origin="structured",
    )
    job = JobOfferProfile(
        job_id="j1",
        job_title="Python Dev",
        required_skills=["Python", "Docker"],
    )
    res = matcher.match(cand, job)
    assert res.missing_skills == ["Docker"]
    assert res.to_verify_skills == []
    assert res.score == pytest.approx(50.0, abs=0.01)


def test_no_job_skills_returns_unavailable_not_penalty(mini_esco_repo: EscoRepository) -> None:
    matcher = SkillsMatcher(esco_repo=mini_esco_repo)
    cand = CandidateProfile(candidate_id="c1", skills=["Python"])
    job = JobOfferProfile(job_id="j1", job_title="General Role", job_description="Friendly team.")
    res = matcher.match(cand, job)
    assert res.status == ComponentStatus.UNAVAILABLE
    assert res.score is None


def test_text_extraction_uses_esco_phrases(mini_esco_repo: EscoRepository) -> None:
    matcher = SkillsMatcher(esco_repo=mini_esco_repo)
    cand = CandidateProfile(
        candidate_id="c1",
        resume_text="Experienced developer working with Postgres, Docker Engine, and supervised learning.",
    )
    job = JobOfferProfile(
        job_id="j1",
        job_title="ML Platform Engineer",
        job_description="We use PostgreSQL, Docker, and machine learning in production.",
    )
    res = matcher.match(cand, job)
    assert res.status == ComponentStatus.AVAILABLE
    assert res.score == 100.0
    assert res.missing_skills == []
