"""Unit tests for Phase 5 Python/HTTP business adapters and fast-path unavailable handling."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx

from src.assistant.adapters.http_adapter import (
    CallableToolAdapter,
    HttpToolAdapter,
    build_teammate_http_adapters,
)
from src.assistant.adapters.registry import AdapterRegistry
from src.assistant.agent import TalentFlowAgent
from src.assistant.config import AssistantConfig
from src.assistant.tool_contracts import ToolResult


def test_callable_tool_adapter_distinguishes_all_statuses():
    ok = CallableToolAdapter("analyze_cv", lambda a: {"candidate_id": a["candidate_id"]})
    assert ok.execute({"candidate_id": "cand_00001"}).status == "success"

    unauth = CallableToolAdapter("analyze_cv", lambda _a: (_ for _ in ()).throw(PermissionError("denied")))
    assert unauth.execute({"candidate_id": "cand_00001"}).status == "unauthorized"

    unavail = CallableToolAdapter("analyze_cv", lambda _a: (_ for _ in ()).throw(NotImplementedError()))
    assert unavail.execute({"candidate_id": "cand_00001"}).status == "unavailable"

    val_err = CallableToolAdapter("analyze_cv", lambda _a: (_ for _ in ()).throw(ValueError("bad")))
    assert val_err.execute({"candidate_id": "cand_00001"}).status == "validation_error"

    exec_err = CallableToolAdapter("analyze_cv", lambda _a: (_ for _ in ()).throw(RuntimeError("boom")))
    assert exec_err.execute({"candidate_id": "cand_00001"}).status == "execution_error"


def test_http_tool_adapters_translate_contracts_and_http_codes():
    fake_client = MagicMock()
    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {
        "results": [{"candidate_id": "cand_00010", "relevance_score": 0.9}]
    }
    fake_client.request.return_value = resp_ok

    adapters = build_teammate_http_adapters("http://backend:8000", http_client=fake_client)
    assert set(adapters.keys()) == {
        "search_candidates",
        "analyze_cv",
        "match_candidate",
        "recommend_candidates",
        "generate_interview",
        "get_recruitment_status",
    }

    res = adapters["search_candidates"].execute(
        {"query": "Python", "filters": {"category": "IT"}, "top_k": 5}
    )
    assert res.status == "success"
    assert res.sources == [{"type": "candidate", "id": "cand_00010"}]
    call_kwargs = fake_client.request.call_args.kwargs
    assert call_kwargs["json"]["query"] == "Python"
    assert call_kwargs["json"]["category"] == "IT"
    assert call_kwargs["json"]["limit"] == 5

    # Test HTTP error mappings
    for code, expected in [
        (401, "unauthorized"),
        (403, "unauthorized"),
        (404, "unavailable"),
        (503, "unavailable"),
        (422, "validation_error"),
        (500, "execution_error"),
    ]:
        fake_client.request.return_value = MagicMock(status_code=code)
        out = adapters["analyze_cv"].execute({"candidate_id": "cand_00001"})
        assert out.status == expected

    fake_client.request.side_effect = httpx.ConnectError("down")
    assert adapters["analyze_cv"].execute({"candidate_id": "cand_00001"}).status == "unavailable"


def test_agent_fast_path_skips_second_llm_call_when_tool_unavailable():
    first_ai = MagicMock()
    first_ai.content = ""
    first_ai.tool_calls = [{"id": "c1", "name": "analyze_cv", "args": {"candidate_id": "cand_00001"}}]
    first_ai.invalid_tool_calls = []
    first_ai.usage_metadata = {"input_tokens": 30, "output_tokens": 10}
    first_ai.response_metadata = {}

    bound_model = MagicMock()
    bound_model.invoke.side_effect = [first_ai]  # Only 1 LLM call allowed!
    chat = MagicMock()
    chat.bind_tools.return_value = bound_model
    llm_mgr = MagicMock()
    llm_mgr.model_name = "llama3.1:8b"
    llm_mgr.config = AssistantConfig(model_name="llama3.1:8b")
    llm_mgr.get_model.return_value = chat

    agent = TalentFlowAgent(llm_manager=llm_mgr, adapter_registry=AdapterRegistry())
    res = agent.invoke("Analyse le CV cand_00001.")
    assert res.status == "completed"
    assert res.unavailable_tool_count == 1
    assert "indisponible" in res.reply.lower()
    assert bound_model.invoke.call_count == 1
