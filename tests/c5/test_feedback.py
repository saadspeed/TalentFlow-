"""Unit tests for Phase 3: Recruiter Feedback Loop & Privacy-Safe MLflow."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.routers.assistant import (
    get_assistant_agent,
    get_feedback_store,
    get_tracker,
    router as assistant_router,
)
from src.assistant.config import AssistantConfig
from src.assistant.feedback import FeedbackStore


def test_feedback_store_upsert_and_no_fake_rate(tmp_path: Path):
    store = FeedbackStore(db_path=tmp_path / "fb.db")

    # Empty store never invents satisfaction_rate
    empty = store.get_summary()
    assert empty.total_count == 0
    assert empty.satisfaction_rate is None

    # Positive feedback
    r1 = store.submit_feedback(
        user_id="rec_1",
        session_id="sess_1",
        response_id="resp_1",
        helpful=True,
        tool_used="search_candidates",
        latency_seconds=1.5,
    )
    assert r1.is_update is False
    assert r1.category is None

    # Update same response -> NO duplicate vote!
    r2 = store.submit_feedback(
        user_id="rec_1",
        session_id="sess_1",
        response_id="resp_1",
        helpful=False,
        category="wrong_tool",
        comment="Contient un nom privé Jean Dupont",
        tool_used="search_candidates",
        latency_seconds=1.5,
    )
    assert r2.is_update is True
    assert r2.category == "wrong_tool"

    s = store.get_summary()
    assert s.total_count == 1
    assert s.positive_count == 0
    assert s.negative_count == 1
    assert s.satisfaction_rate == 0.0
    assert s.by_category == {"wrong_tool": 1}

    # Delete owned feedback
    assert store.delete_feedback(user_id="other_rec", session_id="sess_1", response_id="resp_1") is False
    assert store.delete_feedback(user_id="rec_1", session_id="sess_1", response_id="resp_1") is True
    assert store.get_summary().total_count == 0


def test_feedback_endpoint_privacy_safe_mlflow(tmp_path: Path):
    store = FeedbackStore(db_path=tmp_path / "fb_api.db")
    fake_tracker = MagicMock()
    fake_agent = MagicMock()
    fake_agent.config = AssistantConfig()
    fake_agent.prompt_profile = "optimized"

    app = FastAPI()
    app.include_router(assistant_router)
    app.dependency_overrides[get_feedback_store] = lambda: store
    app.dependency_overrides[get_tracker] = lambda: fake_tracker
    app.dependency_overrides[get_assistant_agent] = lambda: fake_agent
    client = TestClient(app)

    res = client.post(
        "/api/assistant/feedback",
        json={
            "session_id": "sess_a",
            "response_id": "resp_a",
            "helpful": False,
            "category": "incomplete_response",
            "comment": "Confidentiel Marie Curie 0600000000",
            "tool_used": "analyze_cv",
            "latency_seconds": 3.2,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["is_update"] is False
    assert body["summary"]["total_count"] == 1

    # Ensure raw comment / PII NEVER leaked into MLflow call
    fake_tracker.log_module_experiment.assert_called_once()
    call_kw = fake_tracker.log_module_experiment.call_args.kwargs
    assert call_kw["module"] == "feedback"
    assert "Marie Curie" not in str(call_kw)
    assert "0600000000" not in str(call_kw)

    # Summary endpoint works
    summary = client.get("/api/assistant/feedback/summary")
    assert summary.status_code == 200
    assert summary.json()["negative_count"] == 1
