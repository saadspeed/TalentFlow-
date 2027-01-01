"""Unit & integration tests for deterministic final response formatting (10 mandatory cases)."""

from __future__ import annotations

from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from src.assistant.adapters.base import ToolAdapter
from src.assistant.adapters.registry import AdapterRegistry
from src.assistant.agent import TalentFlowAgent
from src.assistant.config import AssistantConfig
from src.assistant.response_formatter import format_structured_response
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


_THREE_CANDIDATES = [
    {
        "candidate_id": "cand_02590",
        "category": "PYTHON_DEVELOPER",
        "relevance_score": 0.8065,
        "matched_skills": ["Python", "Django"],
        "explanation": "Forte proximité sémantique E5 et correspondance Python.",
    },
    {
        "candidate_id": "cand_02489",
        "category": "DATA_SCIENCE",
        "relevance_score": 0.7973,
        "matched_skills": ["Python", "Pandas"],
        "explanation": "Profil orienté data science en Python.",
    },
    {
        "candidate_id": "cand_02394",
        "category": "AVIATION",
        "relevance_score": 0.7494,
        "matched_skills": ["Python"],
        "explanation": "Expérience technique incluant Python.",
    },
]

_FIRST_CV_DATA = {
    "candidate_id": "cand_02590",
    "skills": ["Python", "Django", "Excel", "HTML", "Java"],
    "esco_normalized_skills": ["Python (computer programming)", "Django"],
    "experience_years": None,
    "education": ["B.E. Electronics Mumbai"],
}


def test_1_presents_all_three_candidates():
    """1. All three candidates from search_candidates appear in the final response."""
    out = format_structured_response(
        [
            {"tool_name": "search_candidates", "status": "success", "data": {"results": _THREE_CANDIDATES}},
            {"tool_name": "analyze_cv", "status": "success", "data": _FIRST_CV_DATA},
        ],
        llm_reply="Trois profils pertinents ont été identifiés.",
        user_language="fr",
    )
    assert out is not None
    assert "### Résultats de recherche" in out
    assert "1. **cand_02590**" in out
    assert "2. **cand_02489**" in out
    assert "3. **cand_02394**" in out


def test_2_preserves_exact_candidate_ids():
    """2. Exact candidate IDs and categories are preserved without alteration."""
    out = format_structured_response(
        [{"tool_name": "search_candidates", "status": "success", "data": {"results": _THREE_CANDIDATES}}],
        llm_reply="Synthèse.",
    )
    assert out is not None
    for item in _THREE_CANDIDATES:
        assert item["candidate_id"] in out
        assert item["category"] in out


def test_3_preserves_exact_relevance_scores():
    """3. Exact relevance scores (4 decimals) are preserved."""
    out = format_structured_response(
        [{"tool_name": "search_candidates", "status": "success", "data": {"results": _THREE_CANDIDATES}}],
        llm_reply="Synthèse.",
    )
    assert out is not None
    assert "0.8065" in out
    assert "0.7973" in out
    assert "0.7494" in out


def test_4_presents_detailed_first_candidate_cv_analysis():
    """4. Detailed analysis of first candidate includes skills, ESCO, education, and human reminder."""
    out = format_structured_response(
        [
            {"tool_name": "search_candidates", "status": "success", "data": {"results": _THREE_CANDIDATES}},
            {"tool_name": "analyze_cv", "status": "success", "data": _FIRST_CV_DATA},
        ],
        llm_reply="cand_02590 présente un profil Python/Django solide.",
    )
    assert out is not None
    assert "### Analyse détaillée du premier candidat" in out
    assert "Python, Django, Excel, HTML, Java" in out
    assert "Python (computer programming), Django" in out
    assert "B.E. Electronics Mumbai" in out
    assert "recruteur humain" in out.lower()


def test_5_reports_missing_information_explicitly():
    """5. Missing/null fields (experience_years=None, empty education) are explicitly marked unavailable."""
    out = format_structured_response(
        [
            {
                "tool_name": "analyze_cv",
                "status": "success",
                "data": {
                    "candidate_id": "cand_02590",
                    "skills": ["Python"],
                    "esco_normalized_skills": [],
                    "experience_years": None,
                    "education": [],
                },
            }
        ],
        llm_reply="",
        user_language="fr",
    )
    assert out is not None
    assert "Expérience professionnelle** : Non disponible" in out
    assert "Compétences normalisées ESCO** : Non disponible" in out
    assert "Formation** : Non disponible" in out


def test_6_handles_empty_search_results_without_fabrication():
    """6. Empty search results produce an explicit zero-match message."""
    out = format_structured_response(
        [{"tool_name": "search_candidates", "status": "success", "data": {"total": 0, "results": []}}],
        llm_reply="Aucun profil trouvé.",
        user_language="fr",
    )
    assert out is not None
    assert "Aucun candidat correspondant n'a été trouvé" in out
    assert "cand_" not in out


def test_7_handles_incomplete_candidate_records_gracefully():
    """7. Candidate entries missing optional fields (category, score, explanation) never crash or invent."""
    out = format_structured_response(
        [
            {
                "tool_name": "search_candidates",
                "status": "success",
                "data": {"results": [{"candidate_id": "cand_01111"}]},
            }
        ],
        llm_reply="",
        user_language="fr",
    )
    assert out is not None
    assert "1. **cand_01111**" in out
    assert "Catégorie : Non disponible" in out
    assert "Score de pertinence : Non disponible" in out


def test_8_preserves_s4_sequential_chaining_and_full_3_candidate_output():
    """8. End-to-end agent S4 chains search -> analyze_cv(cand_02590) and outputs all 3 candidates."""
    analyzed_ids: list[str] = []
    registry = AdapterRegistry()
    registry.register(
        _StubAdapter(
            "search_candidates",
            lambda _a: ToolResult(
                tool_name="search_candidates",
                status="success",
                data={"query": "Python", "total": 3, "results": _THREE_CANDIDATES},
                sources=[{"type": "candidate", "id": c["candidate_id"]} for c in _THREE_CANDIDATES],
            ),
        )
    )
    registry.register(
        _StubAdapter(
            "analyze_cv",
            lambda a: (
                analyzed_ids.append(a["candidate_id"])
                or ToolResult(
                    tool_name="analyze_cv",
                    status="success",
                    data={**_FIRST_CV_DATA, "candidate_id": a["candidate_id"]},
                    sources=[{"type": "candidate", "id": a["candidate_id"]}],
                )
            ),
        )
    )

    # Even if Llama only mentions cand_02590 in its free-text conclusion, all 3 candidates appear!
    llm = _FakeLLMManager(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_candidates",
                        "args": {"query": "développeur Python", "filters": {}, "top_k": 3},
                    },
                    {
                        "id": "call_bad",
                        "name": "analyze_cv",
                        "args": {"candidate_id": "cand_00001"},
                    },
                ],
            ),
            AIMessage(content="cand_02590 est le profil le plus proche de la requête Python."),
        ]
    )
    agent = TalentFlowAgent(llm_manager=llm, adapter_registry=registry, track_mlflow=False)
    resp = agent.invoke("Trouve trois développeurs Python, puis analyse le CV du premier candidat.")

    assert resp.status == "completed"
    assert resp.tool_calls_used == ["search_candidates", "analyze_cv"]
    assert analyzed_ids == ["cand_02590"]
    assert resp.active_candidate_id == "cand_02590"
    assert "cand_02590" in resp.reply
    assert "cand_02489" in resp.reply
    assert "cand_02394" in resp.reply
    assert "0.8065" in resp.reply and "0.7973" in resp.reply and "0.7494" in resp.reply
    assert "### Analyse détaillée du premier candidat" in resp.reply
    assert llm._model.calls == 2  # No extra LLM inference added!


def test_9_preserves_independent_multi_tool_calls():
    """9. Independent multi-tool call (get_job + analyze_cv) executes both and preserves facts."""
    registry = AdapterRegistry()
    registry.register(
        _StubAdapter(
            "get_job",
            lambda a: ToolResult(
                tool_name="get_job",
                status="success",
                data={"job_id": a["job_id"], "job_title": "Python Engineer"},
                sources=[{"type": "job", "id": a["job_id"]}],
            ),
        )
    )
    registry.register(
        _StubAdapter(
            "analyze_cv",
            lambda a: ToolResult(
                tool_name="analyze_cv",
                status="success",
                data={**_FIRST_CV_DATA, "candidate_id": a["candidate_id"]},
                sources=[{"type": "candidate", "id": a["candidate_id"]}],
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
            AIMessage(content="Offre job_00001 (Python Engineer) et CV de cand_02233 récupérés."),
        ]
    )
    agent = TalentFlowAgent(llm_manager=llm, adapter_registry=registry, track_mlflow=False)
    resp = agent.invoke("Donne-moi les détails de job_00001 et analyse le CV de cand_02233.")

    assert resp.status == "completed"
    assert resp.tool_calls_used == ["get_job", "analyze_cv"]
    assert "job_00001" in resp.reply
    assert "cand_02233" in resp.reply


def test_10_mlflow_tracking_never_logs_formatted_reply_or_pii():
    """10. MLflow tracking receives only numeric technical metrics, never reply text or CVs."""
    fake_tracker = MagicMock()
    fake_tracker.log_agent_run.return_value = {"tracked": True, "run_id": "run_privacy_ok"}

    registry = AdapterRegistry()
    registry.register(
        _StubAdapter(
            "search_candidates",
            lambda _a: ToolResult(
                tool_name="search_candidates",
                status="success",
                data={"query": "Python", "total": 3, "results": _THREE_CANDIDATES},
                sources=[{"type": "candidate", "id": c["candidate_id"]} for c in _THREE_CANDIDATES],
            ),
        )
    )
    registry.register(
        _StubAdapter(
            "analyze_cv",
            lambda a: ToolResult(
                tool_name="analyze_cv",
                status="success",
                data={**_FIRST_CV_DATA, "candidate_id": a["candidate_id"]},
                sources=[{"type": "candidate", "id": a["candidate_id"]}],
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
            AIMessage(content="Synthèse objective."),
        ]
    )
    agent = TalentFlowAgent(
        llm_manager=llm,
        adapter_registry=registry,
        tracker=fake_tracker,
        track_mlflow=True,
    )
    agent.invoke("Trouve trois développeurs Python, puis analyse le CV du premier candidat.")

    fake_tracker.log_agent_run.assert_called_once()
    call_kwargs = fake_tracker.log_agent_run.call_args.kwargs
    serialized = str(call_kwargs)
    assert "cand_02590" not in serialized
    assert "B.E. Electronics Mumbai" not in serialized
    assert "Synthèse objective" not in serialized
    assert "Trouve trois développeurs" not in serialized
