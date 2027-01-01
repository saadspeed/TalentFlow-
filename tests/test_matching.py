"""Unit and adapter tests for Module 4 core matching engine."""

from __future__ import annotations

import numpy as np
import pytest

from src.matching.adapters import (
    DEFAULT_SYNTHETIC_PATH,
    external_parsed_cv_adapter,
    load_synthetic_candidates,
    synthetic_row_to_profile,
)
from src.matching.embedding_adapter import (
    NullEmbeddingProvider,
    TeamMember2EmbeddingAdapter,
)
from src.matching.engine import match_candidate
from src.matching.esco_repository import EscoRepository
from src.matching.schemas import (
    CandidateProfile,
    ComponentStatus,
    JobOfferProfile,
    MatchingConfig,
    ScoringWeights,
)


@pytest.fixture()
def test_esco() -> EscoRepository:
    return EscoRepository.from_skill_dicts(
        [
            {
                "skill_id": "s_python",
                "preferred_label": "Python (computer programming)",
                "alternative_labels": ["Python"],
                "skill_groups": ["software dev"],
            },
            {
                "skill_id": "s_sql",
                "preferred_label": "SQL",
                "alternative_labels": ["SEQUEL"],
                "skill_groups": ["databases"],
            },
            {
                "skill_id": "s_docker",
                "preferred_label": "Docker",
                "alternative_labels": [],
                "skill_groups": ["cloud"],
            },
            {
                "skill_id": "s_cooking",
                "preferred_label": "cooking",
                "alternative_labels": [],
                "skill_groups": ["hospitality"],
            },
        ]
    )


def _dummy_semantic_adapter(vec_map: dict[str, list[float]]) -> TeamMember2EmbeddingAdapter:
    def encode_fn(texts: list[str]) -> np.ndarray:
        out = []
        for text in texts:
            matched_vec = [0.0, 0.0, 1.0]
            for key, vec in vec_map.items():
                if key.lower() in text.lower():
                    matched_vec = vec
                    break
            out.append(matched_vec)
        return np.asarray(out, dtype=np.float64)

    return TeamMember2EmbeddingAdapter(encode_fn=encode_fn, model_name="mock-team2-v0", embedding_dim=3)


def test_perfect_match_with_semantic_adapter(test_esco: EscoRepository) -> None:
    adapter = _dummy_semantic_adapter({"python": [1.0, 0.0, 0.0]})
    cand = CandidateProfile(
        candidate_id="cand_perf",
        role="Senior Python Engineer",
        seniority="Senior",
        years_experience=7,
        education="MSc",
        skills=["Python", "SQL", "Docker"],
        summary="Senior Python backend engineer with SQL and Docker expertise.",
    )
    job = JobOfferProfile(
        job_id="job_perf",
        job_title="Senior Python Engineer",
        required_skills=["Python", "SQL", "Docker"],
        mandatory_requirements=["Python", "SQL"],
        min_years_experience=5,
        seniority="Senior",
        job_description="Senior Python backend role requiring SQL and Docker.",
    )
    res = match_candidate(cand, job, esco_repo=test_esco, embedding_provider=adapter)
    assert res.final_score == 100.0
    assert res.semantic_score == 100.0
    assert res.lexical_fallback_score is None
    assert res.semantic_method == "semantic_embedding"
    assert res.skills_score == 100.0
    assert res.experience_score == 100.0
    assert res.mandatory_requirements_score == 100.0
    assert res.unmet_mandatory_requirements == []
    assert res.hard_rejected is False


def test_partial_match_and_unmet_mandatory(test_esco: EscoRepository) -> None:
    adapter = _dummy_semantic_adapter({"python": [1.0, 0.0, 0.0]})
    cand = CandidateProfile(
        candidate_id="cand_part",
        role="Mid Python Developer",
        seniority="Mid",
        years_experience=3,
        skills=["Python"],
        summary="Python developer learning backend systems.",
    )
    job = JobOfferProfile(
        job_id="job_part",
        job_title="Senior Python Engineer",
        required_skills=["Python", "SQL", "Docker"],
        mandatory_requirements=["Python", "Docker"],
        min_years_experience=6,
        seniority="Senior",
        job_description="Senior Python developer with Docker and SQL.",
    )
    res = match_candidate(cand, job, esco_repo=test_esco, embedding_provider=adapter)
    assert res.final_score is not None
    assert 0.0 < res.final_score < 100.0
    assert res.unmet_mandatory_requirements == ["Docker"]
    assert res.mandatory_requirements_score == 50.0
    # Default config does NOT auto hard-reject
    assert res.hard_rejected is False


def test_poor_match(test_esco: EscoRepository) -> None:
    adapter = _dummy_semantic_adapter(
        {
            "chef": [0.0, 1.0, 0.0],
            "python": [1.0, 0.0, 0.0],
        }
    )
    cand = CandidateProfile(
        candidate_id="cand_poor",
        role="Chef",
        seniority="Junior",
        years_experience=1,
        skills=["cooking"],
        summary="Chef preparing Mediterranean cuisine.",
    )
    job = JobOfferProfile(
        job_id="job_tech",
        job_title="Senior Python Architect",
        required_skills=["Python", "SQL", "Docker"],
        mandatory_requirements=["Python", "Docker"],
        min_years_experience=8,
        seniority="Senior",
        job_description="Architecting Python and Docker cloud services.",
    )
    res = match_candidate(cand, job, esco_repo=test_esco, embedding_provider=adapter)
    assert res.final_score is not None
    assert res.final_score < 20.0
    assert res.semantic_score == 0.0
    assert res.skills_score == 0.0
    assert res.mandatory_requirements_score == 0.0


def test_lexical_fallback_is_never_labeled_as_semantic(test_esco: EscoRepository) -> None:
    cand = CandidateProfile(
        candidate_id="cand_fb",
        skills=["Python", "SQL"],
        summary="Python SQL backend developer",
    )
    job = JobOfferProfile(
        job_id="job_fb",
        job_title="Python Developer",
        required_skills=["Python", "SQL"],
        job_description="Seeking Python SQL backend developer",
    )
    res = match_candidate(
        cand,
        job,
        config=MatchingConfig(embedding_backend="lexical_fallback"),
        esco_repo=test_esco,
    )
    assert res.semantic_score is None
    assert res.semantic_cosine_raw is None
    assert res.lexical_fallback_score is not None
    assert res.semantic_method == "lexical_tfidf_fallback"
    assert res.scoring_breakdown["semantic"].is_fallback is True
    assert any("NOT true semantic similarity" in w for w in res.warnings)


def test_missing_embeddings_without_fallback_renormalizes_weights(test_esco: EscoRepository) -> None:
    config = MatchingConfig(allow_lexical_fallback=False, use_lexical_fallback_in_total=False)
    cand = CandidateProfile(candidate_id="c1", skills=["Python"], years_experience=5, seniority="Senior")
    job = JobOfferProfile(
        job_id="j1",
        job_title="Senior Python Engineer",
        required_skills=["Python"],
        mandatory_requirements=["Python"],
        min_years_experience=5,
        seniority="Senior",
    )
    res = match_candidate(
        cand,
        job,
        config=config,
        esco_repo=test_esco,
        embedding_provider=NullEmbeddingProvider(),
    )
    assert res.semantic_score is None
    assert res.lexical_fallback_score is None
    assert res.scoring_breakdown["semantic"].status == ComponentStatus.UNAVAILABLE
    assert res.scoring_breakdown["semantic"].effective_weight == 0.0
    # Remaining weights (0.30 + 0.20 + 0.10 = 0.60) renormalize to 1.0 -> perfect 100.0
    assert res.final_score == 100.0
    assert any("renormalized" in w for w in res.warnings)


def test_hard_rejection_only_when_explicit_and_enabled(test_esco: EscoRepository) -> None:
    config = MatchingConfig(
        embedding_backend="lexical_fallback",
        enforce_hard_rejection=True,
    )
    cand = CandidateProfile(candidate_id="c1", skills=["Python"], education="BSc")
    job = JobOfferProfile(
        job_id="j1",
        job_title="Lead Dev",
        required_skills=["Python", "Docker"],
        hard_requirements=["Docker"],
    )
    res = match_candidate(cand, job, config=config, esco_repo=test_esco)
    assert res.hard_rejected is True
    assert len(res.hard_rejection_reasons) == 1

    # Missing education should NOT auto-reject even with enforce_hard_rejection=True
    cand_no_edu = CandidateProfile(candidate_id="c2", skills=["Python", "Docker"], education=None)
    job_edu = JobOfferProfile(
        job_id="j2",
        job_title="Researcher",
        required_skills=["Python"],
        hard_requirements=["PhD"],
    )
    res_edu = match_candidate(cand_no_edu, job_edu, config=config, esco_repo=test_esco)
    assert res_edu.hard_rejected is False
    assert any("not auto-rejected" in w for w in res_edu.warnings)


def test_custom_weights_are_respected(test_esco: EscoRepository) -> None:
    config = MatchingConfig(
        embedding_backend="none",
        weights=ScoringWeights(semantic=0.0, skills=1.0, experience=0.0, mandatory_requirements=0.0),
        allow_lexical_fallback=False,
    )
    cand = CandidateProfile(candidate_id="c1", skills=["Python"])
    job = JobOfferProfile(job_id="j1", job_title="Dev", required_skills=["Python", "SQL"])
    res = match_candidate(cand, job, config=config, esco_repo=test_esco)
    assert res.final_score == pytest.approx(50.0, abs=0.01)


def test_synthetic_candidate_adapter_preserves_resume_id() -> None:
    row = {
        "resume_id": "R_000042",
        "role": "Software Engineer",
        "seniority": "Senior",
        "years_experience": 9,
        "industry": "FinTech",
        "education": "MSc",
        "skills": np.array(["Python", "Docker", "python"]),
        "summary": "Experienced engineer.",
        "experience_bullets": np.array(["Built APIs"]),
    }
    profile = synthetic_row_to_profile(row)
    assert profile.candidate_id == "synth_R_000042"
    assert profile.source_id == "R_000042"
    assert profile.is_synthetic is True
    assert profile.skills == ["Python", "Docker"]
    assert profile.years_experience == 9.0

    # Also verify loading a small slice from actual parquet dataset
    if DEFAULT_SYNTHETIC_PATH.exists():
        loaded = load_synthetic_candidates(limit=5)
        assert len(loaded) == 5
        assert all(p.is_synthetic for p in loaded)
        assert all(p.candidate_id.startswith("synth_") for p in loaded)
        assert all(p.source_id is not None and not p.source_id.startswith("synth_") for p in loaded)


def test_team3_external_adapter() -> None:
    profile = external_parsed_cv_adapter(
        {
            "id": "ext_99",
            "current_title": "Data Scientist",
            "total_experience_years": 4,
            "extracted_skills": ["Python", "SQL"],
            "raw_text": "Worked on ML pipelines",
        }
    )
    assert profile.candidate_id == "ext_99"
    assert profile.role == "Data Scientist"
    assert profile.years_experience == 4.0
    assert profile.skills == ["Python", "SQL"]
