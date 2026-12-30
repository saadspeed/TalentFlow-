"""Automated tests for Module 6: LLM Interview Generation (isolated + deterministic mock)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.database import get_connection
from backend.main import app
from backend.routers.interviews import get_db as get_interviews_db
from backend.routers.interviews import get_llm_service
from backend.services.interview_llm import (
    InterviewLLMService,
    LLMGenerationError,
    LLMUnavailableError,
)


class _RollbackConnection:
    def __init__(self, conn):
        self._conn = conn

    def cursor(self, *args, **kwargs):
        return self._conn.cursor(*args, **kwargs)

    def commit(self):
        pass

    def rollback(self):
        self._conn.rollback()


class _MockLLMService(InterviewLLMService):
    """Deterministic mock LLM provider for automated tests (never pretends to be real)."""

    def __init__(self, *, mode: str = "ok") -> None:
        super().__init__()
        self.mode = mode
        self.model_name = "mock-llm-deterministic"
        self.last_context = None

    def check_health(self) -> dict[str, str]:
        if self.mode == "unavailable":
            return {
                "status": "unavailable",
                "provider": "mock",
                "model_name": self.model_name,
                "detail": "Mock LLM unavailable",
            }
        return {
            "status": "available",
            "provider": "mock",
            "model_name": self.model_name,
            "detail": "Mock LLM ready",
        }

    def generate_interview(self, *, context, interview_type, language, question_count):
        self.last_context = context
        if self.mode == "unavailable":
            raise LLMUnavailableError("Ollama indisponible (test mock).")
        if self.mode == "invalid_json":
            raise LLMGenerationError("JSON invalide (test mock).")

        questions = [
            {
                "question": f"[MOCK {interview_type}/{language}] Question {i + 1} sur {context['job_title']}",
                "evaluation_criteria": f"Critère d'évaluation {i + 1} basé sur {context['category']}.",
            }
            for i in range(question_count)
        ]
        return {
            "model_name": self.model_name,
            "categories": [
                {
                    "name": "Compétences ciblées (Mock)",
                    "questions": questions,
                }
            ],
        }


@pytest.fixture()
def isolated_interview_client():
    with get_connection() as real_conn:
        proxy = _RollbackConnection(real_conn)
        mock_llm = _MockLLMService(mode="ok")

        app.dependency_overrides[get_interviews_db] = lambda: proxy
        app.dependency_overrides[get_llm_service] = lambda: mock_llm
        try:
            with TestClient(app) as client:
                yield client, real_conn, mock_llm
        finally:
            app.dependency_overrides.clear()
            real_conn.rollback()
            with real_conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT setval(
                        'generated_interviews_id_seq',
                        GREATEST(
                            COALESCE(
                                (SELECT MAX(NULLIF(regexp_replace(interview_id, '\\D', '', 'g'), '')::BIGINT) FROM generated_interviews),
                                0
                            ),
                            1
                        ),
                        EXISTS(SELECT 1 FROM generated_interviews)
                    )
                    """
                )
            real_conn.commit()


def test_generate_interview_with_real_context_and_save(isolated_interview_client) -> None:
    client, real_conn, mock_llm = isolated_interview_client
    res = client.post(
        "/api/interviews/generate",
        json={
            "job_id": "job_00001",
            "candidate_id": "cand_00001",
            "interview_type": "technical",
            "language": "fr",
            "question_count": 5,
        },
    )
    assert res.status_code == 201
    body = res.json()
    assert body["interview_id"].startswith("int_")
    assert body["model_name"] == "mock-llm-deterministic"
    total_q = sum(len(c["questions"]) for c in body["categories"])
    assert total_q == 5

    # Verify real DB context was passed to the LLM service
    assert mock_llm.last_context is not None
    assert mock_llm.last_context["job_id"] == "job_00001"
    assert mock_llm.last_context["candidate_id"] == "cand_00001"
    assert len(mock_llm.last_context["job_description"]) > 10
    assert len(mock_llm.last_context["resume_text"]) > 10

    # Verify PostgreSQL persistence & history endpoints
    with real_conn.cursor() as cur:
        cur.execute(
            "SELECT question_count FROM generated_interviews WHERE interview_id = %s",
            (body["interview_id"],),
        )
        row = cur.fetchone()
    assert row is not None
    assert row["question_count"] == 5

    hist = client.get("/api/interviews?job_id=job_00001&candidate_id=cand_00001")
    assert hist.status_code == 200
    assert hist.json()["total"] >= 1

    detail = client.get(f"/api/interviews/{body['interview_id']}")
    assert detail.status_code == 200
    assert detail.json()["interview_id"] == body["interview_id"]


def test_invalid_parameters_and_missing_entities(isolated_interview_client) -> None:
    client, _, _ = isolated_interview_client
    bad_count = client.post(
        "/api/interviews/generate",
        json={
            "job_id": "job_00001",
            "candidate_id": "cand_00001",
            "interview_type": "technical",
            "language": "fr",
            "question_count": 7,
        },
    )
    assert bad_count.status_code == 422

    missing_job = client.post(
        "/api/interviews/generate",
        json={"job_id": "job_999999", "candidate_id": "cand_00001"},
    )
    assert missing_job.status_code == 404

    missing_cand = client.post(
        "/api/interviews/generate",
        json={"job_id": "job_00001", "candidate_id": "cand_999999"},
    )
    assert missing_cand.status_code == 404


def test_llm_unavailable_returns_503(isolated_interview_client) -> None:
    client, _, _ = isolated_interview_client
    app.dependency_overrides[get_llm_service] = lambda: _MockLLMService(mode="unavailable")
    res = client.post(
        "/api/interviews/generate",
        json={"job_id": "job_00001", "candidate_id": "cand_00001"},
    )
    assert res.status_code == 503


def test_llm_json_validation_error_returns_502(isolated_interview_client) -> None:
    client, _, _ = isolated_interview_client
    app.dependency_overrides[get_llm_service] = lambda: _MockLLMService(mode="invalid_json")
    res = client.post(
        "/api/interviews/generate",
        json={"job_id": "job_00001", "candidate_id": "cand_00001"},
    )
    assert res.status_code == 502


def test_modules_1_and_8_no_regression(isolated_interview_client) -> None:
    client, _, _ = isolated_interview_client
    assert client.get("/api/jobs?limit=5").status_code == 200
    assert client.get("/api/candidates?limit=5").status_code == 200
    assert client.get("/api/tracking?limit=5").status_code == 200
