"""FastAPI integration tests for Modules 4 and 5 endpoints."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app
from src.matching.schemas import CandidateProfile, JobOfferProfile
from src.recommendation.ranker import JobNotFoundError

client = TestClient(app)


def test_matching_compare_endpoint() -> None:
    payload = {
        "candidate": {
            "candidate_id": "cand_api_1",
            "role": "Senior Python Engineer",
            "seniority": "Senior",
            "years_experience": 6,
            "skills": ["Python", "PostgreSQL", "Docker"],
            "summary": "Backend engineer specializing in Python and PostgreSQL.",
        },
        "job": {
            "job_id": "job_api_1",
            "job_title": "Senior Backend Developer",
            "required_skills": ["Python", "PostgreSQL", "Docker"],
            "mandatory_requirements": ["Python"],
            "min_years_experience": 5,
            "seniority": "Senior",
            "job_description": "Build scalable Python APIs with PostgreSQL and Docker.",
        },
        "config": {
            "embedding_backend": "lexical_fallback",
        },
    }
    resp = client.post("/api/matching/compare", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["candidate_id"] == "cand_api_1"
    assert data["job_id"] == "job_api_1"
    assert data["final_score"] is not None
    assert data["skills_score"] == 100.0
    assert data["experience_score"] == 100.0
    assert data["mandatory_requirements_score"] == 100.0
    assert "explanation" in data
    assert "warnings" in data
    assert data["semantic_score"] is None
    assert data["semantic_cosine_raw"] is None
    assert data["semantic_method"] == "lexical_tfidf_fallback"


def test_matching_compare_endpoint_with_c2_e5_and_c3_fields() -> None:
    payload = {
        "candidate": {
            "candidate_id": "cand_02361",
            "skills": ["AWS", "SSL", "control systems"],
            "years_experience": 4.3,
            "experience_is_estimated": True,
            "experience_reference_date": "2017-04",
            "internships": [{"start": "2010-06", "end": "2010-08", "months": 2}],
            "education": ["Bachelor of Science: Recording Arts Full Sail"],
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
        },
        "job": {
            "job_id": "job_c3_test",
            "job_title": "Cloud Security Engineer",
            "required_skills": ["AWS", "ICT encryption", "Kubernetes"],
            "min_years_experience": 3,
            "job_description": "AWS cloud security engineer with SSL/ICT encryption and Kubernetes.",
        },
    }
    resp = client.post("/api/matching/compare", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["candidate_id"] == "cand_02361"
    assert data["semantic_cosine_raw"] is not None
    assert -1.0 <= data["semantic_cosine_raw"] <= 1.0
    assert data["semantic_provider_name"] == "c2_e5_shared_engine"
    assert data["experience_is_estimated"] is True
    assert data["internships_count"] == 1
    assert data["candidate_analysis_version"] == "c3-rules-5+f7303d1580a2"
    # C3 is extraction-based -> Kubernetes must be to_verify, NOT proven missing!
    assert "Kubernetes" in data["to_verify_skills"]
    assert "Kubernetes" not in data["missing_skills"]


def test_recommendations_endpoint_validation_errors() -> None:
    resp = client.get("/api/recommendations/job_00001?top_k=0")
    assert resp.status_code == 422

    resp_large = client.get("/api/recommendations/job_00001?top_k=9999")
    assert resp_large.status_code == 422


def test_recommendations_endpoint_unknown_job_returns_404() -> None:
    with patch(
        "src.recommendation.ranker.load_job_from_postgres",
        side_effect=JobNotFoundError("Job offer 'unknown_999' was not found."),
    ):
        resp = client.get("/api/recommendations/unknown_999?top_k=5")
    assert resp.status_code == 404


def test_recommendations_endpoint_success_with_mocked_repo() -> None:
    mock_job = JobOfferProfile(
        job_id="job_mock_1",
        job_title="Python Developer",
        required_skills=["Python", "SQL"],
        job_description="Python and SQL developer role.",
    )
    mock_candidates = [
        CandidateProfile(candidate_id="c_a", skills=["Python", "SQL"], summary="Python SQL dev"),
        CandidateProfile(candidate_id="c_b", skills=[], summary="Sales representative"),
    ]
    with (
        patch("src.recommendation.ranker.load_job_from_postgres", return_value=mock_job),
        patch(
            "src.recommendation.ranker.load_real_candidates_from_postgres",
            return_value=mock_candidates,
        ),
    ):
        resp = client.get("/api/recommendations/job_mock_1?top_k=2")

    assert resp.status_code == 200
    data = resp.json()
    assert data["job_id"] == "job_mock_1"
    assert data["total_candidates_evaluated"] == 2
    assert len(data["recommendations"]) == 2
    assert data["recommendations"][0]["candidate_id"] == "c_a"
    assert data["recommendations"][0]["rank"] == 1


def test_matching_profile_fetch_endpoints() -> None:
    mock_job = JobOfferProfile(
        job_id="job_fetch_1",
        job_title="Data Engineer",
        job_description="Build Python and SQL pipelines.",
    )
    mock_cand = CandidateProfile(
        candidate_id="cand_fetch_1",
        category="INFORMATION_TECHNOLOGY",
        skills=["Python", "SQL"],
    )
    with (
        patch("backend.routers.matching.load_job_from_postgres", return_value=mock_job),
        patch(
            "backend.routers.matching.load_real_candidates_from_postgres",
            return_value=[mock_cand],
        ),
    ):
        j_resp = client.get("/api/matching/jobs/job_fetch_1")
        assert j_resp.status_code == 200
        assert j_resp.json()["job_id"] == "job_fetch_1"

        c_resp = client.get("/api/matching/candidates/cand_fetch_1")
        assert c_resp.status_code == 200
        assert c_resp.json()["candidate_id"] == "cand_fetch_1"

        c_404 = client.get("/api/matching/candidates/cand_missing")
        assert c_404.status_code == 404

    with patch(
        "backend.routers.matching.load_job_from_postgres",
        side_effect=JobNotFoundError("not found"),
    ):
        j_404 = client.get("/api/matching/jobs/job_missing")
        assert j_404.status_code == 404


def test_c5_compatible_post_matching_route() -> None:
    mock_job = JobOfferProfile(
        job_id="job_00030",
        job_title="Python Backend Engineer",
        required_skills=["Python", "PostgreSQL"],
        min_years_experience=3,
        job_description="Python PostgreSQL backend role.",
    )
    mock_cand = CandidateProfile(
        candidate_id="cand_00001",
        category="INFORMATION_TECHNOLOGY",
        skills=["Python"],
        years_experience=4.0,
        skills_extraction_origin="c3_enriched",
        experience_is_estimated=True,
        internships=[{"start": "2020-01", "end": "2020-06", "months": 5}],
    )
    with (
        patch("backend.routers.matching.load_job_from_postgres", return_value=mock_job),
        patch(
            "backend.routers.matching.load_real_candidates_from_postgres",
            return_value=[mock_cand],
        ),
    ):
        resp = client.post(
            "/api/matching",
            json={
                "candidate_id": "cand_00001",
                "job_id": "job_00030",
                "config": {"embedding_backend": "lexical_fallback"},
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["candidate_id"] == "cand_00001"
        assert data["job_id"] == "job_00030"
        assert 0.0 <= data["score"] <= 1.0
        assert data["final_score_100"] == round(data["score"] * 100.0, 2) or abs(
            data["final_score_100"] - data["score"] * 100.0
        ) <= 0.05
        assert isinstance(data["matched_skills"], list)
        assert all(isinstance(s, str) for s in data["matched_skills"])
        assert "Python" in data["matched_skills"]
        assert "PostgreSQL" in data["to_verify_skills"]
        assert data["missing_skills"] == []
        assert data["experience_is_estimated"] is True
        assert data["internships_count"] == 1
        assert bool(data["explanation"])

        # Missing candidate -> 404
        c404 = client.post(
            "/api/matching",
            json={"candidate_id": "cand_99999", "job_id": "job_00030"},
        )
        assert c404.status_code == 404


def test_recommendations_limit_alias_and_conflict_handling() -> None:
    mock_job = JobOfferProfile(
        job_id="job_mock_2",
        job_title="Python Developer",
        required_skills=["Python"],
    )
    mock_cands = [
        CandidateProfile(candidate_id="c1", skills=["Python"], summary="Python"),
        CandidateProfile(candidate_id="c2", skills=[], summary="Sales"),
        CandidateProfile(candidate_id="c3", skills=["Python"], summary="Python dev"),
    ]
    with (
        patch("src.recommendation.ranker.load_job_from_postgres", return_value=mock_job),
        patch(
            "src.recommendation.ranker.load_real_candidates_from_postgres",
            return_value=mock_cands,
        ),
    ):
        # limit alias alone
        r_limit = client.get("/api/recommendations/job_mock_2?limit=2")
        assert r_limit.status_code == 200
        assert len(r_limit.json()["recommendations"]) == 2
        assert r_limit.json()["top_k"] == 2

        # Matching top_k and limit
        r_same = client.get("/api/recommendations/job_mock_2?top_k=2&limit=2")
        assert r_same.status_code == 200
        assert r_same.json()["top_k"] == 2

        # Conflicting top_k and limit -> deterministic 422
        r_conflict = client.get("/api/recommendations/job_mock_2?top_k=2&limit=3")
        assert r_conflict.status_code == 422


def test_collective_routers_registered() -> None:
    paths = set(app.openapi()["paths"].keys())
    for expected in [
        "/health",
        "/api/candidates",
        "/api/jobs",
        "/api/tracking",
        "/api/interviews",
        "/api/search",
        "/api/matching",
        "/api/matching/compare",
        "/api/matching/jobs/{job_id}",
        "/api/matching/candidates/{candidate_id}",
        "/api/recommendations/{job_id}",
        "/api/assistant/chat",
        "/api/assistant/health",
    ]:
        assert expected in paths, f"Missing route: {expected}"
