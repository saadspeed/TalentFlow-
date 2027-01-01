"""Regression tests for S4 deterministic sequential chaining (search_candidates -> analyze_cv)."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from src.assistant.adapters.base import ToolAdapter, UnavailableToolAdapter
from src.assistant.adapters.registry import AdapterRegistry
from src.assistant.agent import TalentFlowAgent
from src.assistant.config import AssistantConfig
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


def _make_search_result(results: list[dict]) -> ToolResult:
    return ToolResult(
        tool_name="search_candidates",
        status="success",
        data={"query": "développeur Python", "total": len(results), "results": results},
        sources=[
            {"type": "candidate", "id": str(r["candidate_id"])}
            for r in results
            if isinstance(r, dict) and r.get("candidate_id")
        ],
    )


def _make_cv_result(candidate_id: str) -> ToolResult:
    return ToolResult(
        tool_name="analyze_cv",
        status="success",
        data={
            "candidate_id": candidate_id,
            "skills": ["Python", "SQL", "Django"],
            "esco_normalized_skills": ["Python (computer programming)", "SQL"],
            "experience_years": 5.0,
            "education": ["Master Informatique"],
        },
        sources=[{"type": "candidate", "id": candidate_id}],
    )


def test_s4_1_search_then_analyze_uses_real_first_id():
    """1. Search then analyze uses the exact first candidate_id returned by Bilal."""
    execution_log: list[tuple[str, dict]] = []

    registry = AdapterRegistry()
    registry.register(
        _StubAdapter(
            "search_candidates",
            lambda args: (
                execution_log.append(("search_candidates", dict(args)))
                or _make_search_result(
                    [
                        {"candidate_id": "cand_02587", "relevance_score": 0.94},
                        {"candidate_id": "cand_02592", "relevance_score": 0.88},
                        {"candidate_id": "cand_02601", "relevance_score": 0.82},
                    ]
                )
            ),
        )
    )
    registry.register(
        _StubAdapter(
            "analyze_cv",
            lambda args: (
                execution_log.append(("analyze_cv", dict(args)))
                or _make_cv_result(args["candidate_id"])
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
                        "args": {"query": "développeur Python", "filters": {}, "top_k": 3},
                    }
                ],
            ),
            AIMessage(
                content="1) Résultats recherche : cand_02587, cand_02592, cand_02601.\n2) Analyse de cand_02587 : Python, SQL, Django (5 ans)."
            ),
        ]
    )
    agent = TalentFlowAgent(llm_manager=llm, adapter_registry=registry, track_mlflow=False)
    resp = agent.invoke("Trouve trois développeurs Python, puis analyse le CV du premier candidat.")

    assert resp.status == "completed"
    assert resp.tool_calls_used == ["search_candidates", "analyze_cv"]
    assert [step[0] for step in execution_log] == ["search_candidates", "analyze_cv"]
    assert execution_log[1][1]["candidate_id"] == "cand_02587"
    assert resp.active_candidate_id == "cand_02587"


def test_s4_2_forbids_simultaneous_search_and_hallucinated_analyze_cv():
    """2. If LLM emits search_candidates + analyze_cv(cand_00001) together, cand_00001 is dropped."""
    analyzed_ids: list[str] = []

    registry = AdapterRegistry()
    registry.register(
        _StubAdapter(
            "search_candidates",
            lambda _args: _make_search_result(
                [
                    {"candidate_id": "cand_02587", "relevance_score": 0.94},
                    {"candidate_id": "cand_02592", "relevance_score": 0.88},
                ]
            ),
        )
    )
    registry.register(
        _StubAdapter(
            "analyze_cv",
            lambda args: (
                analyzed_ids.append(args["candidate_id"])
                or _make_cv_result(args["candidate_id"])
            ),
        )
    )

    # Simulate exact Llama 3.1 8B S4 failure mode: both tools emitted in turn 1 with guessed cand_00001
    llm = _FakeLLMManager(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_search",
                        "name": "search_candidates",
                        "args": {"query": "développeur Python", "filters": {}, "top_k": 3},
                    },
                    {
                        "id": "call_bad_analyze",
                        "name": "analyze_cv",
                        "args": {"candidate_id": "cand_00001"},
                    },
                ],
            ),
            AIMessage(content="Résultats : cand_02587, cand_02592. Analyse : cand_02587."),
        ]
    )
    agent = TalentFlowAgent(llm_manager=llm, adapter_registry=registry, track_mlflow=False)
    resp = agent.invoke("Trouve trois développeurs Python, puis analyse le CV du premier candidat.")

    assert resp.status == "completed"
    assert resp.tool_calls_used == ["search_candidates", "analyze_cv"]
    assert analyzed_ids == ["cand_02587"]
    assert "cand_00001" not in analyzed_ids


def test_s4_3_empty_search_never_calls_analyze_cv():
    """3. Empty search results -> analyze_cv must NOT be called."""
    analyze_called = False

    def _fail_if_called(_args):
        nonlocal analyze_called
        analyze_called = True
        raise AssertionError("analyze_cv must not be called when search returns 0 candidates")

    registry = AdapterRegistry()
    registry.register(_StubAdapter("search_candidates", lambda _a: _make_search_result([])))
    registry.register(_StubAdapter("analyze_cv", _fail_if_called))

    llm = _FakeLLMManager(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_candidates",
                        "args": {"query": "Cobol Quantum", "filters": {}, "top_k": 3},
                    },
                    {
                        "id": "call_2",
                        "name": "analyze_cv",
                        "args": {"candidate_id": "cand_00001"},
                    },
                ],
            ),
            AIMessage(content="Aucun candidat trouvé pour cette recherche."),
        ]
    )
    agent = TalentFlowAgent(llm_manager=llm, adapter_registry=registry, track_mlflow=False)
    resp = agent.invoke("Trouve trois développeurs Cobol Quantum, puis analyse le CV du premier candidat.")

    assert resp.status == "completed"
    assert resp.tool_calls_used == ["search_candidates"]
    assert analyze_called is False


def test_s4_4_unavailable_search_never_calls_analyze_cv():
    """4. Unavailable search module -> analyze_cv must NOT be called."""
    analyze_called = False

    def _fail_if_called(_args):
        nonlocal analyze_called
        analyze_called = True
        raise AssertionError("analyze_cv must not be called when search is unavailable")

    registry = AdapterRegistry()
    registry.register(UnavailableToolAdapter("search_candidates", "Module 2"))
    registry.register(_StubAdapter("analyze_cv", _fail_if_called))

    llm = _FakeLLMManager(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_candidates",
                        "args": {"query": "Python", "filters": {}, "top_k": 3},
                    },
                    {
                        "id": "call_2",
                        "name": "analyze_cv",
                        "args": {"candidate_id": "cand_00001"},
                    },
                ],
            ),
        ]
    )
    agent = TalentFlowAgent(llm_manager=llm, adapter_registry=registry, track_mlflow=False)
    resp = agent.invoke("Trouve trois développeurs Python, puis analyse le CV du premier candidat.")

    assert resp.status == "completed"
    assert resp.tool_calls_used == ["search_candidates"]
    assert resp.unavailable_tool_count == 1
    assert analyze_called is False


def test_s4_5_invalid_candidate_id_from_search_requests_clarification():
    """5. Missing or malformed candidate_id in first search result -> no analyze_cv, ask clarification."""
    analyze_called = False

    def _fail_if_called(_args):
        nonlocal analyze_called
        analyze_called = True
        raise AssertionError("analyze_cv must not be called on invalid candidate_id")

    registry = AdapterRegistry()
    registry.register(
        _StubAdapter(
            "search_candidates",
            lambda _a: _make_search_result([{"candidate_id": "INVALID_99", "relevance_score": 0.9}]),
        )
    )
    registry.register(_StubAdapter("analyze_cv", _fail_if_called))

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
        ]
    )
    agent = TalentFlowAgent(llm_manager=llm, adapter_registry=registry, track_mlflow=False)
    resp = agent.invoke("Trouve trois développeurs Python, puis analyse le CV du premier candidat.")

    assert resp.status == "clarification_needed"
    assert resp.clarification_needed is True
    assert resp.tool_calls_used == ["search_candidates"]
    assert analyze_called is False


def test_s4_6_preserves_conversational_memory_after_sequential_chain():
    """6. After S4 chain completes on cand_02587, Turn 2 resolves 'ses compétences' to cand_02587."""
    registry = AdapterRegistry()
    registry.register(
        _StubAdapter(
            "search_candidates",
            lambda _a: _make_search_result(
                [
                    {"candidate_id": "cand_02587", "relevance_score": 0.94},
                    {"candidate_id": "cand_02592", "relevance_score": 0.88},
                ]
            ),
        )
    )
    registry.register(_StubAdapter("analyze_cv", lambda a: _make_cv_result(a["candidate_id"])))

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
            AIMessage(content="Candidats : cand_02587, cand_02592. Analyse de cand_02587 : Python, SQL, Django."),
            AIMessage(content="Les compétences principales de cand_02587 sont Python, SQL et Django."),
        ]
    )
    agent = TalentFlowAgent(llm_manager=llm, adapter_registry=registry, track_mlflow=False)

    t1 = agent.invoke("Trouve trois développeurs Python, puis analyse le CV du premier candidat.")
    assert t1.active_candidate_id == "cand_02587"

    t2 = agent.invoke(
        "Quelles sont ses compétences principales ?",
        history=[
            {"role": "user", "content": "Trouve trois développeurs Python, puis analyse le CV du premier candidat."},
            {"role": "assistant", "content": t1.reply},
        ],
        conversation_id=t1.conversation_id,
        active_candidate_id=t1.active_candidate_id,
    )
    assert t2.status == "completed"
    assert t2.clarification_needed is False
    assert t2.active_candidate_id == "cand_02587"


def test_s4_7_preserves_independent_multi_tool_calls():
    """7. Independent multi-tool calls with explicit valid IDs still execute in one batch."""
    executed: list[str] = []

    registry = AdapterRegistry()
    registry.register(
        _StubAdapter(
            "get_job",
            lambda a: (
                executed.append(f"get_job:{a['job_id']}")
                or ToolResult(
                    tool_name="get_job",
                    status="success",
                    data={"job_id": a["job_id"], "job_title": "Data Engineer"},
                    sources=[{"type": "job", "id": a["job_id"]}],
                )
            ),
        )
    )
    registry.register(
        _StubAdapter(
            "analyze_cv",
            lambda a: (
                executed.append(f"analyze_cv:{a['candidate_id']}")
                or _make_cv_result(a["candidate_id"])
            ),
        )
    )

    llm = _FakeLLMManager(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "get_job", "args": {"job_id": "job_00001"}},
                    {"id": "c2", "name": "analyze_cv", "args": {"candidate_id": "cand_02233"}},
                ],
            ),
            AIMessage(content="Offre job_00001 et analyse de cand_02233 récupérées."),
        ]
    )
    agent = TalentFlowAgent(llm_manager=llm, adapter_registry=registry, track_mlflow=False)
    resp = agent.invoke("Donne-moi les détails de job_00001 et analyse le CV de cand_02233.")

    assert resp.status == "completed"
    assert executed == ["get_job:job_00001", "analyze_cv:cand_02233"]
    assert resp.tool_calls_used == ["get_job", "analyze_cv"]
