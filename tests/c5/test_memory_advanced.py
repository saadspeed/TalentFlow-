"""Unit tests for Phase 5: Structured Conversational Memory & Ordinal Resolution."""

from __future__ import annotations

from src.assistant.memory_advanced import (
    ConversationMemoryContext,
    compact_history_for_budget,
    resolve_ordinal_reference,
)


def test_ordinal_and_contextual_resolution():
    mem = ConversationMemoryContext(last_search_query="Python SQL")
    mem.record_candidates(["cand_00101", "cand_00202", "cand_00303"])
    mem.record_jobs(["job_00001"])

    assert resolve_ordinal_reference("Analyse le premier.", mem).candidate_ids == ["cand_00101"]
    assert resolve_ordinal_reference("Génère un entretien pour le deuxième.", mem).candidate_ids == ["cand_00202"]
    assert resolve_ordinal_reference("Compare les deux précédents.", mem).candidate_ids == ["cand_00101", "cand_00202"]
    assert resolve_ordinal_reference("Utilise la même offre.", mem).job_id == "job_00001"
    assert resolve_ordinal_reference("Reprends notre dernière recherche.", mem).search_query == "Python SQL"


def test_missing_reference_requests_clarification_never_guesses():
    mem = ConversationMemoryContext()
    r1 = resolve_ordinal_reference("Génère un entretien pour le deuxième.", mem)
    assert r1.needs_clarification is True
    assert r1.candidate_ids == []

    r2 = resolve_ordinal_reference("Utilise la même offre.", mem)
    assert r2.needs_clarification is True
    assert r2.job_id is None


def test_history_compaction_preserves_exact_ids():
    msgs = [
        {"role": "user", "content": "Consulte cand_00007 et job_00042."},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "Autre question 1"},
        {"role": "assistant", "content": "Réponse 1"},
        {"role": "user", "content": "Autre question 2"},
        {"role": "assistant", "content": "Réponse 2"},
    ]
    recent, preserved_ids = compact_history_for_budget(msgs, keep_recent=2)
    assert len(recent) == 2
    assert "cand_00007" in preserved_ids
    assert "job_00042" in preserved_ids
