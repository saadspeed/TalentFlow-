"""Unit tests for Phase 4 integration of Reda (C4) and Saad (C1) HTTP adapters."""

from __future__ import annotations

from unittest.mock import MagicMock

from src.assistant.adapters.http_adapter import build_teammate_http_adapters
from src.assistant.adapters.registry import create_default_registry


class _FakeResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def test_all_8_tools_detected_from_openapi():
    openapi = {
        "openapi": "3.1.0",
        "paths": {
            "/api/search": {"post": {}},
            "/api/candidates/{candidate_id}/analysis": {"get": {}},
            "/api/matching": {"post": {}},
            "/api/recommendations/{job_id}": {"get": {}},
            "/api/interviews/generate": {"post": {}},
            "/api/tracking": {"get": {}},
        },
    }
    client = MagicMock()
    client.request.return_value = _FakeResp(200, openapi)
    reg = create_default_registry(internal_api_url="http://127.0.0.1:8001", http_client=client)
    statuses = reg.list_statuses()
    assert len(statuses) == 9  # 8 business tools + search_hr_documents (HR RAG)
    assert all(v == "connected" for v in statuses.values())


def test_generate_interview_maps_number_of_questions_to_question_count():
    client = MagicMock()
    client.request.return_value = _FakeResp(
        201,
        {
            "interview_id": "int_00001",
            "job_id": "job_00001",
            "candidate_id": "cand_02590",
            "question_count": 5,
            "categories": [],
        },
    )
    adapters = build_teammate_http_adapters("http://127.0.0.1:8001", http_client=client)
    res = adapters["generate_interview"].execute(
        {"job_id": "job_00001", "candidate_id": "cand_02590", "number_of_questions": 7}
    )
    assert res.status == "success"
    sent_body = client.request.call_args.kwargs["json"]
    assert sent_body["question_count"] == 5  # Nearest allowed in {5, 10, 15}
    assert sent_body["interview_type"] == "technical"
    assert sent_body["language"] == "fr"
    assert {"type": "interview", "id": "int_00001"} in res.sources


def test_match_recommend_and_tracking_http_adapters():
    def _router(method, url, json=None, params=None, timeout=None):
        if url.endswith("/api/matching"):
            return _FakeResp(
                200,
                {
                    "job_id": json["job_id"],
                    "candidate_id": json["candidate_id"],
                    "score": 0.72,
                    "final_score_100": 72.0,
                    "matched_skills": ["Python"],
                    "missing_skills": [],
                    "to_verify_skills": ["Kubernetes"],
                },
            )
        if "/api/recommendations/" in url:
            return _FakeResp(
                200,
                {
                    "job_id": "job_00001",
                    "recommendations": [{"rank": 1, "candidate_id": "cand_02590", "final_score": 73.5}],
                },
            )
        if url.endswith("/api/tracking"):
            return _FakeResp(
                200,
                {
                    "total": 1,
                    "applications": [{"application_id": "app_00001", "stage": "received"}],
                },
            )
        return _FakeResp(404, {"detail": "Not Found"})

    client = MagicMock()
    client.request.side_effect = _router
    adapters = build_teammate_http_adapters("http://127.0.0.1:8001", http_client=client)

    r_match = adapters["match_candidate"].execute({"job_id": "job_00001", "candidate_id": "cand_02590"})
    assert r_match.status == "success"
    assert r_match.data["score"] == 0.72

    r_rec = adapters["recommend_candidates"].execute({"job_id": "job_00001", "top_k": 5})
    assert r_rec.status == "success"
    assert r_rec.sources == [{"type": "candidate", "id": "cand_02590"}]

    r_trk = adapters["get_recruitment_status"].execute({"job_id": "job_00001"})
    assert r_trk.status == "success"
    assert r_trk.sources == [{"type": "application", "id": "app_00001"}]
