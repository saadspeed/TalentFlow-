"""Integration & regression tests for C5 + Bilal (C2 Search) + Yassir (C3 CV Analysis)."""

from __future__ import annotations

import httpx
from langchain_core.messages import AIMessage

from src.assistant.adapters.base import ToolAdapter
from src.assistant.adapters.http_adapter import build_teammate_http_adapters
from src.assistant.adapters.registry import AdapterRegistry
from src.assistant.agent import TalentFlowAgent
from src.assistant.config import AssistantConfig
from src.assistant.entities import resolve_entities
from src.assistant.tool_contracts import ToolResult


class _FakeModel:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def bind_tools(self, _schemas):
        return self

    def invoke(self, _messages):
        if self.calls >= len(self._responses):
            raise AssertionError("Unexpected extra LLM invocation")
        item = self._responses[self.calls]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


class _FakeLLMManager:
    def __init__(self, responses):
        self.config = AssistantConfig(model_name="llama3.1:8b", max_tool_calls=5)
        self.model_name = "llama3.1:8b"
        self._model = _FakeModel(responses)

    def get_model(self):
        return self._model


class _StubAdapter(ToolAdapter):
    def __init__(self, tool_name: str, fn):
        self.tool_name = tool_name
        self._fn = fn

    def execute(self, arguments):
        return self._fn(arguments)


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FakeHttpClient:
    def __init__(self, responder):
        self._responder = responder

    def request(self, method, url, json=None, params=None, timeout=None):
        return self._responder(method, url, json, params, timeout)


def test_j05_missing_candidate_requests_clarification_without_llm_call():
    """J05 regression: 'Analyse le CV de ce candidat.' with no history must NOT call analyze_cv."""
    res_ent = resolve_entities([{"role": "user", "content": "Analyse le CV de ce candidat."}])
    assert res_ent.clarification_needed is True
    assert res_ent.active_candidate_id is None

    agent = TalentFlowAgent(
        llm_manager=_FakeLLMManager([AssertionError("LLM must not be called for J05")]),
        adapter_registry=AdapterRegistry(),
        track_mlflow=False,
    )
    resp = agent.invoke("Analyse le CV de ce candidat.")
    assert resp.status == "clarification_needed"
    assert resp.clarification_needed is True
    assert resp.tool_calls_used == []


def test_multi_tool_search_then_analyze_is_not_blocked_by_j05():
    """Multi-tool prompt 'Trouve trois développeurs Python, puis analyse le CV du premier candidat.' must pass."""
    res_ent = resolve_entities(
        [
            {
                "role": "user",
                "content": "Trouve trois développeurs Python, puis analyse le CV du premier candidat.",
            }
        ]
    )
    assert res_ent.clarification_needed is False


def test_http_adapter_distinguishes_candidate_404_from_unavailable_route():
    """HTTP 404 with 'Candidate not found' -> status='not_found'; generic 404 -> 'unavailable'."""
    client_not_found = _FakeHttpClient(
        lambda *_: _FakeResponse(404, {"detail": "Candidate not found"})
    )
    adapters_nf = build_teammate_http_adapters("http://127.0.0.1:8001", http_client=client_not_found)
    r_nf = adapters_nf["analyze_cv"].execute({"candidate_id": "cand_99999"})
    assert r_nf.status == "not_found"
    assert r_nf.error_code == "ENTITY_NOT_FOUND"

    client_unmounted = _FakeHttpClient(
        lambda *_: _FakeResponse(404, {"detail": "Not Found"})
    )
    adapters_un = build_teammate_http_adapters("http://127.0.0.1:8001", http_client=client_unmounted)
    r_un = adapters_un["analyze_cv"].execute({"candidate_id": "cand_00001"})
    assert r_un.status == "unavailable"
    assert r_un.error_code == "HTTP_404"


def test_http_adapter_handles_503_and_timeout_honestly():
    """Unavailable or timed-out teammate services return status='unavailable' with no fake data."""
    client_503 = _FakeHttpClient(lambda *_: _FakeResponse(503, {"detail": "Index unavailable"}))
    adapters_503 = build_teammate_http_adapters("http://127.0.0.1:8001", http_client=client_503)
    res_503 = adapters_503["search_candidates"].execute({"query": "Python", "top_k": 3})
    assert res_503.status == "unavailable"
    assert res_503.data is None

    def _raise_timeout(*_):
        raise httpx.ReadTimeout("timeout")

    adapters_to = build_teammate_http_adapters(
        "http://127.0.0.1:8001",
        http_client=_FakeHttpClient(_raise_timeout),
    )
    res_to = adapters_to["analyze_cv"].execute({"candidate_id": "cand_00001"})
    assert res_to.status == "unavailable"
    assert res_to.error_code == "SERVICE_TIMEOUT"


def test_multi_tool_chaining_updates_active_candidate_for_followup_memory():
    """search_candidates -> analyze_cv sets active_candidate_id so Turn 2 resolves unambiguously."""
    registry = AdapterRegistry()
    registry.register(
        _StubAdapter(
            "search_candidates",
            lambda args: ToolResult(
                tool_name="search_candidates",
                status="success",
                data={
                    "query": args["query"],
                    "total": 3,
                    "results": [
                        {"candidate_id": "cand_00010", "relevance_score": 0.91},
                        {"candidate_id": "cand_00020", "relevance_score": 0.85},
                        {"candidate_id": "cand_00030", "relevance_score": 0.80},
                    ],
                },
                sources=[
                    {"type": "candidate", "id": "cand_00010"},
                    {"type": "candidate", "id": "cand_00020"},
                    {"type": "candidate", "id": "cand_00030"},
                ],
            ),
        )
    )
    registry.register(
        _StubAdapter(
            "analyze_cv",
            lambda args: ToolResult(
                tool_name="analyze_cv",
                status="success",
                data={
                    "candidate_id": args["candidate_id"],
                    "skills": ["Python", "SQL", "FastAPI"],
                    "esco_normalized_skills": ["Python (computer programming)", "SQL"],
                    "experience_years": 4.0,
                    "education": ["Master Data Science"],
                },
                sources=[{"type": "candidate", "id": args["candidate_id"]}],
            ),
        )
    )

    llm = _FakeLLMManager(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_candidates",
                        "args": {"query": "Python", "filters": {}, "top_k": 3},
                    }
                ],
            ),
            AIMessage(
                content="Candidats trouvés : cand_00010, cand_00020, cand_00030. Analyse de cand_00010 : Python, SQL, FastAPI (4 ans)."
            ),
            AIMessage(content="Les compétences principales de cand_00010 sont Python, SQL et FastAPI."),
        ]
    )
    agent = TalentFlowAgent(llm_manager=llm, adapter_registry=registry, track_mlflow=False)

    turn1 = agent.invoke("Trouve trois développeurs Python, puis analyse le CV du premier candidat.")
    assert turn1.status == "completed"
    assert turn1.tool_calls_used == ["search_candidates", "analyze_cv"]
    assert turn1.active_candidate_id == "cand_00010"
    assert "tool_search_candidates_seconds" in turn1.timing_breakdown
    assert "tool_analyze_cv_seconds" in turn1.timing_breakdown

    turn2 = agent.invoke(
        "Quelles sont ses compétences principales ?",
        history=[
            {"role": "user", "content": "Trouve trois développeurs Python, puis analyse le CV du premier candidat."},
            {"role": "assistant", "content": turn1.reply},
        ],
        active_candidate_id=turn1.active_candidate_id,
    )
    assert turn2.status == "completed"
    assert turn2.clarification_needed is False
    assert turn2.active_candidate_id == "cand_00010"
