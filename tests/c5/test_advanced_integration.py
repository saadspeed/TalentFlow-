"""End-to-end wiring tests proving all 6 Advanced HR Copilot modules run inside LangGraph."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from langchain_core.messages import AIMessageChunk

from src.assistant.adapters.rag_adapter import (
    HRDocumentRAGAdapter,
    reset_active_rag_user_id,
    set_active_rag_user_id,
)
from src.assistant.adapters.registry import create_default_registry
from src.assistant.agent import TalentFlowAgent
from src.assistant.feedback import FeedbackStore
from src.assistant.memory_advanced import ConversationMemoryContext
from src.assistant.rag import HRDocumentRAGStore
from src.assistant.state import create_initial_state


def test_rag_tool_registered_and_enforces_server_user_id(tmp_path: Path):
    store = HRDocumentRAGStore(storage_dir=tmp_path / "rag")
    store.ingest_bytes(
        data="Politique interne : délai de réponse de 5 jours ouvrés.".encode("utf-8"),
        filename="politique_rh.txt",
        owner_id="rec_alice",
        shared=False,
    )
    adapter = HRDocumentRAGAdapter(store=store)

    tok_a = set_active_rag_user_id("rec_alice")
    try:
        res_a = adapter.execute({"query": "délai de réponse", "top_k": 3})
        assert res_a.status == "success"
        assert res_a.data["count"] == 1
        assert res_a.sources[0]["type"] == "hr_document"
    finally:
        reset_active_rag_user_id(tok_a)

    tok_b = set_active_rag_user_id("rec_bob")
    try:
        res_b = adapter.execute({"query": "délai de réponse", "top_k": 3})
        assert res_b.status == "success"
        assert res_b.data["count"] == 0
    finally:
        reset_active_rag_user_id(tok_b)

    reg = create_default_registry(internal_api_url="")
    assert reg.list_statuses()["search_hr_documents"] == "connected"


def test_entity_node_wires_planner_hitl_and_ordinal_memory():
    fake_llm = MagicMock()
    fake_model = MagicMock()
    fake_model.bind_tools.return_value = fake_model
    fake_llm.get_model.return_value = fake_model
    fake_llm.model_name = "llama3.1:8b"
    fake_llm.config = TalentFlowAgent.__init__  # unused placeholder replaced below

    from src.assistant.config import AssistantConfig

    fake_llm.config = AssistantConfig()
    agent = TalentFlowAgent(
        llm_manager=fake_llm,
        adapter_registry=create_default_registry(internal_api_url=""),
        fast_path_greetings=True,
    )

    # 1. Planner HITL pause wired into _entity_resolution_node
    state_hitl = create_initial_state(
        messages=[SimpleNamespace(content="Recommande trois candidats pour job_00001 puis prépare un entretien pour celui que je choisirai.")],
        active_job_id="job_00001",
    )
    upd = agent._entity_resolution_node(state_hitl)
    assert upd["execution_plan"]["workflow_name"] == "recommend_then_interview_hitl"
    assert upd["pending_confirmation"]["tool_name"] == "generate_interview"

    # 2. Ordinal memory wired into _entity_resolution_node
    mem = ConversationMemoryContext()
    mem.record_candidates(["cand_00101", "cand_00202", "cand_00303"])
    state_ord = create_initial_state(
        messages=[SimpleNamespace(content="Analyse le deuxième candidat.")],
        memory_context=mem.model_dump(),
    ) if False else {
        **create_initial_state(messages=[SimpleNamespace(content="Analyse le deuxième candidat.")]),
        "memory_context": mem.model_dump(),
    }
    upd_ord = agent._entity_resolution_node(state_ord)
    assert upd_ord["active_candidate_id"] == "cand_00202"


def test_no_double_llm_call_and_true_stream_when_needed():
    from src.assistant.config import AssistantConfig

    # Case 1: _llm_node already returned a complete reply -> MUST NOT call stream() a second time
    fake_llm = MagicMock()
    fake_model = MagicMock()
    fake_model.bind_tools.return_value = fake_model
    fake_model.invoke.return_value = AIMessageChunk(content="Réponse complète")
    fake_llm.get_model.return_value = fake_model
    fake_llm.model_name = "llama3.1:8b"
    fake_llm.config = AssistantConfig()

    agent = TalentFlowAgent(
        llm_manager=fake_llm,
        adapter_registry=create_default_registry(internal_api_url=""),
        fast_path_greetings=False,
    )
    events = [ev for ev, _ in agent.invoke_stream("Explique brièvement ton rôle.")]
    token_events = [e for e in events if e.event_type == "response_token"]
    assert [e.message for e in token_events] == ["Réponse complète"]
    assert all(e.generation_mode == "llm_single_pass" for e in token_events)
    fake_model.stream.assert_not_called()

    # Case 2: No reply produced yet -> true ChatOllama.stream() executes
    fake_model2 = MagicMock()
    fake_model2.bind_tools.return_value = fake_model2
    fake_model2.invoke.return_value = AIMessageChunk(content="")
    fake_model2.stream.return_value = iter([
        AIMessageChunk(content="Bon"),
        AIMessageChunk(content="jour "),
        AIMessageChunk(content="recruteur !"),
    ])
    fake_llm2 = MagicMock()
    fake_llm2.get_model.return_value = fake_model2
    fake_llm2.model_name = "llama3.1:8b"
    fake_llm2.config = AssistantConfig()
    agent2 = TalentFlowAgent(
        llm_manager=fake_llm2,
        adapter_registry=create_default_registry(internal_api_url=""),
        fast_path_greetings=False,
    )
    events2 = [ev for ev, _ in agent2.invoke_stream("Explique brièvement ton rôle.")]
    token_events2 = [e for e in events2 if e.event_type == "response_token"]
    assert [e.message for e in token_events2] == ["Bon", "jour ", "recruteur !"]
    assert all(e.generation_mode == "llm_stream" for e in token_events2)
    fake_model2.stream.assert_called_once()


def test_feedback_server_metadata_prevents_latency_spoofing(tmp_path: Path):
    store = FeedbackStore(db_path=tmp_path / "fb_sec.db")
    store.register_response(
        user_id="rec_1",
        session_id="sess_1",
        response_id="resp_1",
        tool_used="get_job",
        latency_seconds=0.42,
        model_name="llama3.1:8b",
    )
    meta = store.get_response_meta(user_id="rec_1", session_id="sess_1", response_id="resp_1")
    assert meta is not None and meta["latency_seconds"] == 0.42
    # Another user CANNOT read rec_1's response metadata
    assert store.get_response_meta(user_id="rec_2", session_id="sess_1", response_id="resp_1") is None
