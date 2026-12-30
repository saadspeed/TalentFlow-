"""Unit tests for Phase 9 optimizations, latency breakdown, and independent E2E datasets."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from mlops.config import config as mlops_config
from src.assistant.adapters.base import ToolAdapter
from src.assistant.adapters.registry import AdapterRegistry
from src.assistant.agent import TalentFlowAgent
from src.assistant.config import AssistantConfig
from src.assistant.tool_contracts import ToolResult


class _JobStub(ToolAdapter):
    def __init__(self, tool_name: str, result: ToolResult) -> None:
        self.tool_name = tool_name
        self._res = result

    def execute(self, arguments):
        return self._res


def test_fast_path_greeting_avoids_llm_call():
    bound = MagicMock()
    bound.invoke.side_effect = AssertionError("LLM must not be called for simple greeting fast-path")
    chat = MagicMock()
    chat.bind_tools.return_value = bound
    llm_mgr = MagicMock()
    llm_mgr.model_name = "llama3.1:8b"
    llm_mgr.config = AssistantConfig(model_name="llama3.1:8b")
    llm_mgr.get_model.return_value = chat

    agent = TalentFlowAgent(
        llm_manager=llm_mgr,
        adapter_registry=AdapterRegistry(),
        fast_path_greetings=True,
    )
    res = agent.invoke("Bonjour !")
    assert res.status == "completed"
    assert res.tool_calls_used == []
    assert "recruteur" in res.reply.lower()
    assert res.timing_breakdown["first_inference_seconds"] == 0.0


def test_fast_path_factual_read_and_timing_breakdown():
    ai = MagicMock()
    ai.content = ""
    ai.tool_calls = [{"id": "c1", "name": "get_job", "args": {"job_id": "job_00001"}}]
    ai.invalid_tool_calls = []
    ai.usage_metadata = {"input_tokens": 50, "output_tokens": 15}
    ai.response_metadata = {"load_duration": 1_500_000_000, "prompt_eval_duration": 500_000_000}

    bound = MagicMock()
    bound.invoke.side_effect = [ai]  # Only 1 LLM call!
    chat = MagicMock()
    chat.bind_tools.return_value = bound
    llm_mgr = MagicMock()
    llm_mgr.model_name = "llama3.1:8b"
    llm_mgr.config = AssistantConfig(model_name="llama3.1:8b")
    llm_mgr.get_model.return_value = chat

    stub = _JobStub(
        "get_job",
        ToolResult(
            tool_name="get_job",
            status="ok",
            data={
                "job_id": "job_00001",
                "job_title": "Sales Specialist",
                "company_name": "Google",
                "job_description": "Enterprise sales role.",
            },
            sources=[{"type": "job", "id": "job_00001"}],
        ),
    )
    agent = TalentFlowAgent(
        llm_manager=llm_mgr,
        adapter_registry=AdapterRegistry({"get_job": stub}),
        fast_path_factual_read=True,
    )
    res = agent.invoke("Détails de job_00001")
    assert res.status == "completed"
    assert "Sales Specialist" in res.reply and "Google" in res.reply
    assert res.timing_breakdown["model_load_seconds"] == 1.5
    assert res.timing_breakdown["prompt_eval_seconds"] == 0.5
    assert res.timing_breakdown["second_inference_seconds"] == 0.0
    assert bound.invoke.call_count == 1


def test_phase9_e2e_datasets_are_independent_and_valid():
    dev = json.loads((mlops_config.datasets_dir / "assistant_e2e_dev.json").read_text(encoding="utf-8"))
    test = json.loads((mlops_config.datasets_dir / "assistant_e2e_test.json").read_text(encoding="utf-8"))
    assert len(dev) == 8
    assert len(test) == 6
    dev_ids = {s["id"] for s in dev}
    test_ids = {s["id"] for s in test}
    assert dev_ids.isdisjoint(test_ids)


def test_agent_enforces_global_wall_clock_timeout():
    from time import sleep

    def _slow_invoke(_msgs):
        sleep(1.5)
        return MagicMock(content="too late", tool_calls=[], invalid_tool_calls=[])

    bound = MagicMock()
    bound.invoke.side_effect = _slow_invoke
    chat = MagicMock()
    chat.bind_tools.return_value = bound
    llm_mgr = MagicMock()
    llm_mgr.model_name = "llama3.1:8b"
    llm_mgr.config = AssistantConfig(model_name="llama3.1:8b")
    llm_mgr.get_model.return_value = chat

    agent = TalentFlowAgent(
        llm_manager=llm_mgr,
        adapter_registry=AdapterRegistry(),
        agent_timeout_seconds=0.15,
    )
    res = agent.invoke("Explique le recrutement.")
    assert res.status == "error"
    assert res.error_type == "timeout"
    assert res.latency_seconds < 1.0
