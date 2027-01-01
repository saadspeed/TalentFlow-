"""Unit tests for experience and seniority compatibility matching (Module 4)."""

from __future__ import annotations

import pytest

from src.matching.experience_matcher import (
    ExperienceMatcher,
    extract_years_experience,
    parse_seniority,
)
from src.matching.schemas import (
    CandidateProfile,
    ComponentStatus,
    JobOfferProfile,
    SeniorityLevel,
)


def test_parse_seniority_levels() -> None:
    assert parse_seniority("Junior") == SeniorityLevel.JUNIOR
    assert parse_seniority("Entry Level Software Engineer") == SeniorityLevel.JUNIOR
    assert parse_seniority("Mid") == SeniorityLevel.MID
    assert parse_seniority("Senior Backend Developer") == SeniorityLevel.SENIOR
    assert parse_seniority("Staff Engineer") == SeniorityLevel.LEAD
    assert parse_seniority("Director of Engineering") == SeniorityLevel.EXECUTIVE
    assert parse_seniority("Accountant") is None


def test_extract_years_experience() -> None:
    assert extract_years_experience("Minimum 5+ years of experience in Python") == (5.0, None)
    assert extract_years_experience("We require 3-5 years of backend development") == (3.0, 5.0)
    assert extract_years_experience("No prior professional experience required") == (0.0, None)
    assert extract_years_experience("Great collaborative team with strong growth") == (None, None)


def test_exact_experience_and_seniority_match() -> None:
    matcher = ExperienceMatcher()
    cand = CandidateProfile(candidate_id="c1", years_experience=6, seniority="Senior")
    job = JobOfferProfile(
        job_id="j1",
        job_title="Senior Engineer",
        min_years_experience=5,
        seniority="Senior",
    )
    res = matcher.match(cand, job)
    assert res.status == ComponentStatus.AVAILABLE
    assert res.score == 100.0
    assert res.years_score == 100.0
    assert res.seniority_score == 100.0


def test_underqualified_experience_is_proportional() -> None:
    matcher = ExperienceMatcher()
    cand = CandidateProfile(candidate_id="c1", years_experience=2, seniority="Junior")
    job = JobOfferProfile(
        job_id="j1",
        job_title="Mid Engineer",
        min_years_experience=4,
        seniority="Mid",
    )
    res = matcher.match(cand, job)
    assert res.status == ComponentStatus.AVAILABLE
    assert res.years_score == pytest.approx(50.0, abs=0.01)
    assert res.seniority_score == pytest.approx(65.0, abs=0.01)
    # 0.70 * 50 + 0.30 * 65 = 54.5
    assert res.score == pytest.approx(54.5, abs=0.01)


def test_missing_experience_does_not_penalize() -> None:
    matcher = ExperienceMatcher()
    cand = CandidateProfile(candidate_id="c1", resume_text="Python SQL Docker")
    job = JobOfferProfile(
        job_id="j1",
        job_title="Software Engineer",
        job_description="years of experience in software engineering",  # no digits like DB!
    )
    res = matcher.match(cand, job)
    assert res.status == ComponentStatus.UNAVAILABLE
    assert res.score is None
    assert len(res.warnings) >= 1


def test_seniority_only_fallback_when_years_missing() -> None:
    matcher = ExperienceMatcher()
    cand = CandidateProfile(candidate_id="c1", seniority="Senior")
    job = JobOfferProfile(job_id="j1", job_title="Senior Data Scientist")
    res = matcher.match(cand, job)
    assert res.status == ComponentStatus.AVAILABLE
    assert res.years_score is None
    assert res.seniority_score == 100.0
    assert res.score == 100.0
