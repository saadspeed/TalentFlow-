"""Unit & integration tests for verified default AdapterRegistry auto-loading (10 mandatory cases)."""

from __future__ import annotations

import httpx
from langchain_core.messages import AIMessage

from src.assistant.adapters.registry import (
    AdapterRegistry,
    create_default_registry,
    probe_available_http_tools,
)
from src.assistant.agent import TalentFlowAgent
from src.assistant.config import AssistantConfig
from src.assistant.tool_contracts import TOOL_REGISTRY


class _FakeResponse:
    def __init__(self, status_code: int, payload=None, json_error: bool = False):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("Invalid JSON")
        return self._payload


class _FakeHttpClient:
    def __init__(self, handler):
        self._handler = handler

    def request(self, method, url, json=None, params=None, timeout=None):
        return self._handler(method, url, json, params, timeout)


_LIVE_BILAL_YASSIR_OPENAPI = {
    "openapi": "3.1.0",
    "paths": {
        "/api/search": {"post": {}},
        "/api/candidates/{candidate_id}/analysis": {"get": {}},
        "/api/jobs": {"get": {}},
    },
}


def test_1_auto_loads_available_bilal_and_yassir_adapters():
    """1. Live FastAPI exposing Bilal & Yassir routes -> search_candidates & analyze_cv connected."""
    client = _FakeHttpClient(
        lambda method, url, *_: _FakeResponse(200, _LIVE_BILAL_YASSIR_OPENAPI)
    )
    registry = create_default_registry(
        internal_api_url="http://127.0.0.1:8001",
        http_client=client,
    )
    statuses = registry.list_statuses()
    assert statuses["get_job"] == "connected"
    assert statuses["list_jobs"] == "connected"
    assert statuses["search_candidates"] == "connected"
    assert statuses["analyze_cv"] == "connected"
    assert statuses["match_candidate"] == "unavailable"
    assert statuses["recommend_candidates"] == "unavailable"
    assert statuses["generate_interview"] == "unavailable"
    assert statuses["get_recruitment_status"] == "unavailable"


def test_2_missing_configuration_keeps_http_tools_unavailable(monkeypatch):
    """2. Empty/missing TALENTFLOW_INTERNAL_API_URL -> only PostgreSQL job tools connected."""
    monkeypatch.delenv("TALENTFLOW_INTERNAL_API_URL", raising=False)
    monkeypatch.delenv("TALENTFLOW_ENABLED_HTTP_TOOLS", raising=False)
    registry = create_default_registry(internal_api_url="")
    statuses = registry.list_statuses()
    assert statuses["get_job"] == "connected"
    assert statuses["list_jobs"] == "connected"
    for name in (
        "search_candidates",
        "analyze_cv",
        "match_candidate",
        "recommend_candidates",
        "generate_interview",
        "get_recruitment_status",
    ):
        assert statuses[name] == "unavailable"


def test_3_invalid_url_rejected_safely():
    """3. Malformed or non-HTTP URLs never mark any HTTP tool connected."""
    for bad_url in ("not-a-url", "ftp://backend:8000", "http://bad host:8000"):
        assert probe_available_http_tools(bad_url) == set()
        reg = create_default_registry(internal_api_url=bad_url)
        statuses = reg.list_statuses()
        assert statuses["search_candidates"] == "unavailable"
        assert statuses["analyze_cv"] == "unavailable"


def test_4_unreachable_api_marks_http_tools_unavailable():
    """4. Unreachable FastAPI server -> probe fails gracefully, all HTTP tools unavailable."""
    def _raise_connect(*_):
        raise httpx.ConnectError("Connection refused")

    reg = create_default_registry(
        internal_api_url="http://127.0.0.1:19999",
        http_client=_FakeHttpClient(_raise_connect),
    )
    statuses = reg.list_statuses()
    assert statuses["search_candidates"] == "unavailable"
    assert statuses["analyze_cv"] == "unavailable"


def test_5_http_timeout_handled_on_probe_and_execution():
    """5. HTTP timeout during probe marks unavailable; timeout during execution returns unavailable."""
    def _raise_timeout(*_):
        raise httpx.ReadTimeout("timed out")

    reg_probe_to = create_default_registry(
        internal_api_url="http://127.0.0.1:8001",
        http_client=_FakeHttpClient(_raise_timeout),
    )
    assert reg_probe_to.list_statuses()["search_candidates"] == "unavailable"

    def _ok_probe_then_timeout(method, url, *_):
        if url.endswith("/openapi.json"):
            return _FakeResponse(200, _LIVE_BILAL_YASSIR_OPENAPI)
        raise httpx.ReadTimeout("slow search")

    reg_exec_to = create_default_registry(
        internal_api_url="http://127.0.0.1:8001",
        http_client=_FakeHttpClient(_ok_probe_then_timeout),
    )
    assert reg_exec_to.list_statuses()["search_candidates"] == "connected"
    res = reg_exec_to.execute("search_candidates", {"query": "Python", "filters": {}, "top_k": 3})
    assert res.status == "unavailable"
    assert res.error_code == "SERVICE_TIMEOUT"


def test_6_invalid_json_from_probe_or_endpoint():
    """6. Invalid JSON on OpenAPI probe marks unavailable; invalid JSON on tool call returns execution_error."""
    reg_bad_probe = create_default_registry(
        internal_api_url="http://127.0.0.1:8001",
        http_client=_FakeHttpClient(lambda *_: _FakeResponse(200, json_error=True)),
    )
    assert reg_bad_probe.list_statuses()["search_candidates"] == "unavailable"

    def _ok_probe_bad_payload(method, url, *_):
        if url.endswith("/openapi.json"):
            return _FakeResponse(200, _LIVE_BILAL_YASSIR_OPENAPI)
        return _FakeResponse(200, json_error=True)

    reg_bad_exec = create_default_registry(
        internal_api_url="http://127.0.0.1:8001",
        http_client=_FakeHttpClient(_ok_probe_bad_payload),
    )
    res = reg_bad_exec.execute("analyze_cv", {"candidate_id": "cand_00001"})
    assert res.status == "execution_error"
    assert res.error_code == "INVALID_JSON"


def test_7_unavailable_adapter_returns_explicit_unavailable_result():
    """7. Undelivered or disabled tool returns UnavailableToolAdapter result with data=None."""
    client = _FakeHttpClient(lambda *_: _FakeResponse(200, _LIVE_BILAL_YASSIR_OPENAPI))
    reg = create_default_registry(
        internal_api_url="http://127.0.0.1:8001",
        enabled_http_tools={"search_candidates"},
        http_client=client,
    )
    assert reg.list_statuses()["search_candidates"] == "connected"
    assert reg.list_statuses()["analyze_cv"] == "unavailable"
    out = reg.execute("analyze_cv", {"candidate_id": "cand_00001"})
    assert out.status == "unavailable"
    assert out.data is None


def test_8_registry_statuses_exact_keys_and_no_unknown_tools(monkeypatch):
    """8. Registry exposes exact 8 canonical tools and ignores unknown tools in env var."""
    monkeypatch.setenv("TALENTFLOW_ENABLED_HTTP_TOOLS", "search_candidates,nonexistent_tool")
    client = _FakeHttpClient(lambda *_: _FakeResponse(200, _LIVE_BILAL_YASSIR_OPENAPI))
    reg = create_default_registry(
        internal_api_url="http://127.0.0.1:8001",
        http_client=client,
    )
    statuses = reg.list_statuses()
    assert set(statuses.keys()) == set(TOOL_REGISTRY.keys())
    assert len(statuses) == 9  # 8 business tools + search_hr_documents (HR RAG)
    assert statuses["search_candidates"] == "connected"
    assert statuses["analyze_cv"] == "unavailable"


def test_9_preserves_get_job_and_list_jobs_even_when_http_api_fails():
    """9. PostgreSQL job tools remain connected even when HTTP API is unreachable."""
    def _down(*_):
        raise httpx.ConnectError("down")

    reg = create_default_registry(
        internal_api_url="http://127.0.0.1:19999",
        http_client=_FakeHttpClient(_down),
    )
    statuses = reg.list_statuses()
    assert statuses["get_job"] == "connected"
    assert statuses["list_jobs"] == "connected"


def test_10_preserves_s4_sequential_chaining_with_auto_loaded_registry():
    """10. Auto-loaded default registry works seamlessly with S4 sequential chaining."""
    def _handler(method, url, json_body, params, timeout):
        if url.endswith("/openapi.json"):
            return _FakeResponse(200, _LIVE_BILAL_YASSIR_OPENAPI)
        if url.endswith("/api/search"):
            return _FakeResponse(
                200,
                {
                    "query": json_body["query"],
                    "total": 3,
                    "results": [
                        {"candidate_id": "cand_02590", "category": "PYTHON_DEVELOPER", "relevance_score": 0.8065},
                        {"candidate_id": "cand_02489", "category": "DATA_SCIENCE", "relevance_score": 0.7973},
                        {"candidate_id": "cand_02394", "category": "AVIATION", "relevance_score": 0.7494},
                    ],
                },
            )
        if url.endswith("/api/candidates/cand_02590/analysis"):
            return _FakeResponse(
                200,
                {
                    "candidate_id": "cand_02590",
                    "skills": ["Python", "Django"],
                    "esco_normalized_skills": ["Python (computer programming)"],
                    "experience_years": None,
                    "education": ["B.E. Electronics Mumbai"],
                },
            )
        return _FakeResponse(404, {"detail": "Not Found"})

    registry = create_default_registry(
        internal_api_url="http://127.0.0.1:8001",
        http_client=_FakeHttpClient(_handler),
    )
    assert registry.list_statuses()["search_candidates"] == "connected"
    assert registry.list_statuses()["analyze_cv"] == "connected"

    class _FakeModel:
        def __init__(self):
            self._calls = 0
            self._resps = [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "c1",
                            "name": "search_candidates",
                            "args": {"query": "Python", "filters": {}, "top_k": 3},
                        },
                        {
                            "id": "c2_bad",
                            "name": "analyze_cv",
                            "args": {"candidate_id": "cand_00001"},
                        },
                    ],
                ),
                AIMessage(content="Trois candidats Python identifiés et premier profil analysé."),
            ]

        def bind_tools(self, _):
            return self

        def invoke(self, _):
            r = self._resps[self._calls]
            self._calls += 1
            return r

    class _FakeMgr:
        config = AssistantConfig(model_name="llama3.1:8b", max_tool_calls=5)
        model_name = "llama3.1:8b"

        def __init__(self):
            self._m = _FakeModel()

        def get_model(self):
            return self._m

    agent = TalentFlowAgent(llm_manager=_FakeMgr(), adapter_registry=registry, track_mlflow=False)
    resp = agent.invoke("Trouve trois développeurs Python, puis analyse le CV du premier candidat.")

    assert resp.status == "completed"
    assert resp.tool_calls_used == ["search_candidates", "analyze_cv"]
    assert resp.active_candidate_id == "cand_02590"
    assert "cand_02590" in resp.reply
    assert "cand_02489" in resp.reply
    assert "cand_02394" in resp.reply
