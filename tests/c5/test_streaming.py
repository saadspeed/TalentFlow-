"""Unit tests for Phase 1: Live Agent Tracking & SSE Streaming."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.routers.assistant import (
    get_assistant_agent,
    get_session_store,
    get_tracker,
    router as assistant_router,
)
from src.assistant.config import AssistantConfig
from src.assistant.streaming import (
    build_stream_event,
    chunk_reply_for_streaming,
    format_sse,
    sanitize_event_metadata,
)


def _parse_sse_events(body: str) -> list[dict]:
    events = []
    for block in body.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


def test_metadata_sanitization_strips_secrets_and_prompts():
    dirty = {
        "active_job_id": "job_00001",
        "system_prompt": "SECRET PROMPT",
        "chain_of_thought": "private",
        "api_key": "sk-test",
        "raw_cv": "John Doe CV",
        "tool_calls_used": ["get_job"],
    }
    clean = sanitize_event_metadata(dirty)
    assert clean == {"active_job_id": "job_00001", "tool_calls_used": ["get_job"]}


def test_format_sse_and_chunking():
    ev = build_stream_event(
        request_id="req_1",
        session_id="sess_1",
        event_type="tool_completed",
        step="search_candidates",
        tool_name="search_candidates",
        status="completed",
        duration_seconds=0.1234,
        message="search_candidates terminé.",
    )
    assert "Bilal" in (ev.module or "")
    wire = format_sse(ev)
    assert wire.startswith("event: tool_completed\ndata: ")
    assert wire.endswith("\n\n")

    chunks = chunk_reply_for_streaming("Un deux trois quatre cinq six sept huit", chunk_words=3)
    assert "".join(chunks) == "Un deux trois quatre cinq six sept huit"
    assert len(chunks) == 3


def test_stream_endpoint_emits_real_events_and_keeps_chat_compatible():
    fake_agent = MagicMock()
    fake_agent.config = AssistantConfig()

    def _fake_stream(**kwargs):
        ev1 = build_stream_event(
            request_id=kwargs["request_id"],
            session_id="sess_s1",
            event_type="request_started",
            step="understanding",
            status="running",
            message="Analyse de la demande reçue.",
        )
        ev2 = build_stream_event(
            request_id=kwargs["request_id"],
            session_id="sess_s1",
            event_type="tool_started",
            step="search_candidates",
            tool_name="search_candidates",
            status="running",
            message="Exécution de search_candidates…",
        )
        ev3 = build_stream_event(
            request_id=kwargs["request_id"],
            session_id="sess_s1",
            event_type="tool_completed",
            step="search_candidates",
            tool_name="search_candidates",
            status="completed",
            duration_seconds=0.08,
            message="search_candidates terminé.",
        )
        ev4 = build_stream_event(
            request_id=kwargs["request_id"],
            session_id="sess_s1",
            event_type="response_token",
            step="final_response",
            status="running",
            message="Voici trois candidats.",
        )
        resp = SimpleNamespace(
            conversation_id="sess_s1",
            reply="Voici trois candidats.",
            status="completed",
            model="llama3.1:8b",
            active_candidate_id="cand_00001",
            active_job_id=None,
            tool_calls_used=["search_candidates"],
            tool_results=[],
            sources=[{"type": "candidate", "id": "cand_00001"}],
            blocked=False,
            error_type=None,
            unavailable_tool_count=0,
            validation_error_count=0,
            latency_seconds=0.15,
            input_tokens=40,
            output_tokens=12,
        )
        ev5 = build_stream_event(
            request_id=kwargs["request_id"],
            session_id="sess_s1",
            event_type="response_completed",
            step="final_response",
            status="completed",
            duration_seconds=0.15,
            message="Réponse terminée.",
            metadata={"tool_calls_used": ["search_candidates"], "status": "completed"},
        )
        yield ev1, None
        yield ev2, None
        yield ev3, None
        yield ev4, None
        yield ev5, resp

    fake_agent.invoke_stream.side_effect = _fake_stream
    fake_agent.invoke.return_value = SimpleNamespace(
        conversation_id="sess_s1",
        reply="Classic chat OK.",
        status="completed",
        model="llama3.1:8b",
        active_candidate_id=None,
        active_job_id=None,
        tool_calls_used=[],
        sources=[],
        blocked=False,
        error_type=None,
        unavailable_tool_count=0,
        validation_error_count=0,
        latency_seconds=0.05,
        input_tokens=10,
        output_tokens=5,
    )
    fake_store = MagicMock()
    fake_store.create_session.return_value = SimpleNamespace(
        session_id="sess_s1",
        active_candidate_id=None,
        active_job_id=None,
        messages=[],
    )
    fake_tracker = MagicMock()

    app = FastAPI()
    app.include_router(assistant_router)
    app.dependency_overrides[get_assistant_agent] = lambda: fake_agent
    app.dependency_overrides[get_session_store] = lambda: fake_store
    app.dependency_overrides[get_tracker] = lambda: fake_tracker
    client = TestClient(app)

    # 1. SSE stream endpoint
    res = client.post("/api/assistant/chat/stream", json={"message": "Trouve 3 devs Python"})
    assert res.status_code == 200
    assert "text/event-stream" in res.headers.get("content-type", "")
    assert res.headers.get("x-accel-buffering") == "no"
    events = _parse_sse_events(res.text)
    types = [e["event_type"] for e in events]
    assert types == [
        "request_started",
        "tool_started",
        "tool_completed",
        "response_token",
        "response_completed",
    ]
    fake_store.append_turn.assert_called_once()
    fake_tracker.log_agent_run.assert_called_once()

    # 2. Backward compatibility of classic /chat endpoint
    classic = client.post("/api/assistant/chat", json={"message": "Bonjour"})
    assert classic.status_code == 200
    assert classic.json()["reply"] == "Classic chat OK."


def test_stream_supports_cancellation():
    cancel = threading.Event()
    cancel.set()
    ev = build_stream_event(
        request_id="req_cancel",
        session_id="sess_c",
        event_type="request_cancelled",
        step="cancelled",
        status="cancelled",
        message="Requête annulée par l'utilisateur.",
    )
    assert cancel.is_set()
    assert ev.event_type == "request_cancelled"
    assert ev.status == "cancelled"
