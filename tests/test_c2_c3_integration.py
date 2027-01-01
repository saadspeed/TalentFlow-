"""Integration and unit tests for C2 (shared E5 engine) and C3 (enriched JSON profiles)."""

from __future__ import annotations

import numpy as np
import pytest

from src.matching.adapters import (
    DEFAULT_C3_ENRICHED_PATH,
    c3_profile_to_candidate,
    coerce_candidate_profile,
    load_c3_enriched_candidates,
)
from src.matching.embedding_adapter import C2E5EmbeddingProvider, map_cosine_to_score
from src.matching.engine import MatchingEngine, match_candidate
from src.matching.esco_repository import EscoRepository
from src.matching.experience_matcher import ExperienceMatcher
from src.matching.schemas import (
    CandidateProfile,
    ComponentStatus,
    JobOfferProfile,
    MatchType,
    MatchingConfig,
)
from src.matching.skills_matcher import SkillsMatcher
from src.recommendation.ranker import recommend_candidates


class _FakeC2Engine:
    """Deterministic stub mimicking C2's E5EmbeddingEngine interface (no network/torch)."""

    model_name = "intfloat/multilingual-e5-base"
    expected_dim = 4
    max_seq_length = 512

    def __init__(self) -> None:
        self.query_calls: list[list[str]] = []
        self.passage_calls: list[list[str]] = []

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        self.query_calls.append(list(queries))
        vecs = []
        for q in queries:
            if "python" in q.lower():
                vecs.append([1.0, 0.0, 0.0, 0.0])
            else:
                vecs.append([0.0, 1.0, 0.0, 0.0])
        return np.asarray(vecs, dtype=np.float32)

    def encode_passages(self, passages: list[str]) -> np.ndarray:
        self.passage_calls.append(list(passages))
        vecs = []
        for p in passages:
            if "python" in p.lower():
                vecs.append([0.9, 0.43589, 0.0, 0.0])
            else:
                vecs.append([0.0, 1.0, 0.0, 0.0])
        return np.asarray(vecs, dtype=np.float32)


@pytest.fixture()
def c3_esco_repo() -> EscoRepository:
    return EscoRepository.from_skill_dicts(
        [
            {
                "skill_id": "d32db06e-bd06-4415-a7ab-1b0ee68caa9a",
                "preferred_label": "ICT encryption",
                "alternative_labels": ["SSL"],
                "skill_groups": ["security"],
            },
            {
                "skill_id": "4ff549c3-daa5-4def-9916-301c7bdf13b8",
                "preferred_label": "control systems",
                "alternative_labels": [],
                "skill_groups": ["automation"],
            },
            {
                "skill_id": "s_python",
                "preferred_label": "Python (computer programming)",
                "alternative_labels": ["Python"],
                "skill_groups": ["software dev"],
            },
        ]
    )


def test_real_c3_enriched_loading_and_contract() -> None:
    if not DEFAULT_C3_ENRICHED_PATH.exists():
        pytest.skip("candidates_enriched.json not generated locally")
    profiles = load_c3_enriched_candidates()
    assert len(profiles) == 2647
    sample = next(p for p in profiles if p.candidate_id == "cand_02361")
    assert sample.skills_extraction_origin == "c3_enriched"
    assert sample.years_experience == 4.3
    assert sample.experience_is_estimated is True
    assert sample.experience_reference_date == "2017-04"
    assert len(sample.internships) == 1
    assert len(sample.skill_details) == len(sample.skills)
    assert sample.analysis_version == "c3-rules-5+f7303d1580a2"
    assert "d32db06e-bd06-4415-a7ab-1b0ee68caa9a" in sample.esco_skill_ids


def test_c3_esco_id_and_null_name_matching_plus_to_verify(c3_esco_repo: EscoRepository) -> None:
    raw_c3 = {
        "candidate_id": "cand_02361",
        "skills": ["AWS", "SSL", "control systems"],
        "years_experience": 4.3,
        "experience_is_estimated": True,
        "experience_reference_date": "2017-04",
        "internships": [{"start": "2010-06", "end": "2010-08", "months": 2}],
        "education": ["BSc"],
        "job_titles": ["Audio/Visual Technician"],
        "esco_skill_ids": [
            "d32db06e-bd06-4415-a7ab-1b0ee68caa9a",
            "4ff549c3-daa5-4def-9916-301c7bdf13b8",
        ],
        "skill_details": [
            {"name": "AWS", "skill_id": None, "esco_label": None},
            {"name": "SSL", "skill_id": "d32db06e-bd06-4415-a7ab-1b0ee68caa9a", "esco_label": "ICT encryption"},
            {"name": "control systems", "skill_id": "4ff549c3-daa5-4def-9916-301c7bdf13b8", "esco_label": "control systems"},
        ],
        "analysis_version": "c3-rules-5+f7303d1580a2",
    }
    cand = coerce_candidate_profile(raw_c3)
    job = JobOfferProfile(
        job_id="j_c3",
        job_title="Cloud Engineer",
        required_skills=["ICT encryption", "AWS", "Kubernetes"],
    )
    matcher = SkillsMatcher(esco_repo=c3_esco_repo)
    res = matcher.match(cand, job)

    matched_by_job = {m.job_skill: m for m in res.matched_skills}
    assert "ICT encryption" in matched_by_job  # ESCO ID match (SSL -> ICT encryption)
    assert matched_by_job["ICT encryption"].match_type == MatchType.ALIAS
    assert "AWS" in matched_by_job  # null skill_id -> normalized name match
    assert matched_by_job["AWS"].match_type == MatchType.EXACT
    # Unmatched skill on C3 extraction MUST be 'to_verify', never confirmed 'missing'
    assert res.to_verify_skills == ["Kubernetes"]
    assert res.missing_skills == []
    assert res.score == pytest.approx(66.67, abs=0.01)


def test_c3_unknown_and_estimated_experience_and_internships() -> None:
    matcher = ExperienceMatcher()
    job = JobOfferProfile(job_id="j1", job_title="Backend Engineer", min_years_experience=4)

    # Unknown years_experience = None (must NOT become 0!)
    cand_unknown = c3_profile_to_candidate(
        {
            "candidate_id": "c_unk",
            "skills": [],
            "years_experience": None,
            "experience_is_estimated": False,
            "experience_reference_date": None,
            "internships": [{"start": "2020-01", "end": "2020-06", "months": 5}],
            "education": [],
            "job_titles": [],
            "esco_skill_ids": [],
            "skill_details": [],
            "analysis_version": "c3-rules-5+test",
        }
    )
    res_unk = matcher.match(cand_unknown, job)
    assert res_unk.status == ComponentStatus.UNAVAILABLE
    assert res_unk.score is None
    assert res_unk.internships_count == 1
    assert any("unknown (not treated as 0)" in w for w in res_unk.warnings)
    assert any("internship" in w.lower() for w in res_unk.warnings)

    # Estimated duration flagged transparently
    cand_est = c3_profile_to_candidate(
        {
            "candidate_id": "c_est",
            "skills": [],
            "years_experience": 4.3,
            "experience_is_estimated": True,
            "experience_reference_date": "2017-04",
            "internships": [{"start": "2010-06", "end": "2010-08", "months": 2}],
            "education": [],
            "job_titles": [],
            "esco_skill_ids": [],
            "skill_details": [],
            "analysis_version": "c3-rules-5+test",
        }
    )
    res_est = matcher.match(cand_est, job)
    assert res_est.status == ComponentStatus.AVAILABLE
    assert res_est.score == 100.0
    assert res_est.is_estimated is True
    assert res_est.reference_date == "2017-04"
    assert res_est.internships_count == 1
    assert any("estimated" in w.lower() for w in res_est.warnings)


def test_c2_provider_uses_queries_passages_and_caches_embeddings(c3_esco_repo: EscoRepository) -> None:
    fake_engine = _FakeC2Engine()
    provider = C2E5EmbeddingProvider(engine=fake_engine, score_mode="raw_cosine_0_100")

    cands = [
        CandidateProfile(candidate_id="c1", skills=["Python"], summary="Python engineer"),
        CandidateProfile(candidate_id="c2", skills=[], summary="Sales manager"),
    ]
    job = JobOfferProfile(job_id="j1", job_title="Python Dev", required_skills=["Python"])

    # First call encodes 1 query + 2 passages
    res1 = provider.compute_batch_similarity(cands, job)
    assert len(fake_engine.query_calls) == 1
    assert len(fake_engine.passage_calls) == 1
    assert res1[0].semantic_cosine_raw == pytest.approx(0.9, abs=1e-4)
    assert res1[0].semantic_score == pytest.approx(90.0, abs=0.01)
    assert res1[1].semantic_cosine_raw == pytest.approx(0.0, abs=1e-4)

    # Second call with same candidates + same job -> 100% cache hit, ZERO re-encoding!
    res2 = provider.compute_batch_similarity(cands, job)
    assert len(fake_engine.query_calls) == 1
    assert len(fake_engine.passage_calls) == 1
    assert res2[0].semantic_cosine_raw == res1[0].semantic_cosine_raw
    stats = provider.cache_stats()
    assert stats["hits"] == 3  # 1 job + 2 candidates
    assert stats["misses"] == 3
    assert stats["candidate_entries"] == 2
    assert stats["job_entries"] == 1

    # Different job reuses cached candidate passages (only 1 new query call!)
    job2 = JobOfferProfile(job_id="j2", job_title="Sales Role", job_description="Sales role")
    provider.compute_batch_similarity(cands, job2)
    assert len(fake_engine.query_calls) == 2
    assert len(fake_engine.passage_calls) == 1  # ZERO passage re-encoding!


def test_semantic_calibration_modes() -> None:
    score_raw, _ = map_cosine_to_score(0.85, mode="raw_cosine_0_100")
    assert score_raw == 85.0

    score_none, warnings_none = map_cosine_to_score(0.85, mode="none")
    assert score_none is None
    assert any("excluded" in w for w in warnings_none)

    score_cal, _ = map_cosine_to_score(0.85, mode="linear_calibrated", cal_min=0.75, cal_max=0.95)
    assert score_cal == pytest.approx(50.0, abs=0.01)

    with pytest.raises(ValueError):
        map_cosine_to_score(0.85, mode="linear_calibrated")  # missing bounds!


def test_empty_and_malformed_inputs(c3_esco_repo: EscoRepository) -> None:
    with pytest.raises(ValueError):
        c3_profile_to_candidate({"skills": []})  # missing candidate_id

    fake_engine = _FakeC2Engine()
    provider = C2E5EmbeddingProvider(engine=fake_engine)
    empty_cand = CandidateProfile(candidate_id="c_empty")
    job = JobOfferProfile(job_id="j1", job_title="Python Dev", required_skills=["Python"])
    res = match_candidate(empty_cand, job, esco_repo=c3_esco_repo, embedding_provider=provider)
    assert res.semantic_cosine_raw is None
    assert res.semantic_score is None


def test_recommendations_with_real_c3_and_stub_c2_cache(c3_esco_repo: EscoRepository) -> None:
    fake_engine = _FakeC2Engine()
    provider = C2E5EmbeddingProvider(engine=fake_engine, score_mode="none")
    engine = MatchingEngine(
        config=MatchingConfig(semantic_score_mode="none"),
        esco_repo=c3_esco_repo,
        embedding_provider=provider,
    )
    job = JobOfferProfile(
        job_id="j_rec",
        job_title="Python Security Engineer",
        required_skills=["Python", "ICT encryption"],
    )
    cands = [
        c3_profile_to_candidate(
            {
                "candidate_id": "c_match",
                "skills": ["SSL", "Python"],
                "years_experience": 5.0,
                "experience_is_estimated": False,
                "experience_reference_date": None,
                "internships": [],
                "education": ["MSc"],
                "job_titles": ["Python Engineer"],
                "esco_skill_ids": ["d32db06e-bd06-4415-a7ab-1b0ee68caa9a", "s_python"],
                "skill_details": [
                    {"name": "SSL", "skill_id": "d32db06e-bd06-4415-a7ab-1b0ee68caa9a", "esco_label": "ICT encryption"},
                    {"name": "Python", "skill_id": "s_python", "esco_label": "Python (computer programming)"},
                ],
                "analysis_version": "c3-rules-5+test",
            }
        ),
        c3_profile_to_candidate(
            {
                "candidate_id": "c_other",
                "skills": ["control systems"],
                "years_experience": None,
                "experience_is_estimated": False,
                "experience_reference_date": None,
                "internships": [],
                "education": [],
                "job_titles": ["Operator"],
                "esco_skill_ids": ["4ff549c3-daa5-4def-9916-301c7bdf13b8"],
                "skill_details": [
                    {"name": "control systems", "skill_id": "4ff549c3-daa5-4def-9916-301c7bdf13b8", "esco_label": "control systems"},
                ],
                "analysis_version": "c3-rules-5+test",
            }
        ),
    ]
    resp = recommend_candidates(
        "j_rec",
        top_k=2,
        engine=engine,
        job_loader=lambda _: job,
        real_candidate_loader=lambda: cands,
    )
    assert resp.total_candidates_evaluated == 2
    assert resp.recommendations[0].candidate_id == "c_match"
    assert resp.recommendations[0].semantic_cosine_raw is not None
    # mode='none' excludes semantic from total -> skills only = 100.0
    assert resp.recommendations[0].final_score == 100.0
    assert resp.recommendations[1].match.missing_skills == []
    assert set(resp.recommendations[1].match.to_verify_skills) == {"Python", "ICT encryption"}


def test_c3_canonical_cache_and_vectorized_cosine_parity(c3_esco_repo: EscoRepository) -> None:
    """Ensure C3 canonical skill caching and vectorized batch cosine stay consistent."""
    matcher = SkillsMatcher(esco_repo=c3_esco_repo)
    cand = c3_profile_to_candidate(
        {
            "candidate_id": "cand_cache_1",
            "skills": ["SSL", "AWS"],
            "years_experience": 3.0,
            "experience_is_estimated": False,
            "experience_reference_date": None,
            "internships": [],
            "education": [],
            "job_titles": [],
            "esco_skill_ids": ["d32db06e-bd06-4415-a7ab-1b0ee68caa9a"],
            "skill_details": [
                {"name": "SSL", "skill_id": "d32db06e-bd06-4415-a7ab-1b0ee68caa9a", "esco_label": "ICT encryption"},
                {"name": "AWS", "skill_id": None, "esco_label": None},
            ],
            "analysis_version": "c3-rules-5+test",
        }
    )
    job = JobOfferProfile(job_id="j_cache", job_title="Security", required_skills=["ICT encryption", "AWS"])
    res1 = matcher.match(cand, job)
    res2 = matcher.match(cand, job)
    assert res1.score == res2.score == 100.0
    assert len(matcher._c3_canonical_cache) == 1

    # Verify vectorized batch cosine matches per-item cosine exactly
    fake = _FakeC2Engine()
    prov = C2E5EmbeddingProvider(engine=fake)
    cands = [
        CandidateProfile(candidate_id="vc1", summary="Python dev"),
        CandidateProfile(candidate_id="vc2", summary="Sales lead"),
        CandidateProfile(candidate_id="vc3"),  # empty text edge case
    ]
    batch = prov.compute_batch_similarity(cands, JobOfferProfile(job_id="vj1", job_title="Python"))
    assert batch[0].semantic_cosine_raw == pytest.approx(0.9, abs=1e-4)
    assert batch[1].semantic_cosine_raw == pytest.approx(0.0, abs=1e-4)
    assert batch[2].semantic_cosine_raw is None
    assert prov.cache_stats()["candidate_entries"] == 2

