"""Unit tests for Phase 4: Bounded Multi-Tool Workflow Planner."""

from __future__ import annotations

import pytest

from src.assistant.planner import (
    ExecutionPlan,
    PlanStep,
    build_execution_plan,
    validate_execution_plan,
)


def test_simple_query_returns_none_no_extra_overhead():
    assert build_execution_plan("Donne-moi les détails de job_00001.") is None
    assert build_execution_plan("Liste les offres disponibles.") is None


def test_all_five_workflows_planned_correctly():
    # W1: Search -> Analyze first (S4)
    p1 = build_execution_plan("Trouve trois développeurs Python et analyse le premier.")
    assert p1 is not None and p1.workflow_name == "search_then_analyze_s4"
    assert [s.tool_name for s in p1.steps] == ["search_candidates", "analyze_cv"]

    # W2: Job -> Recommend
    p2 = build_execution_plan("Récupère l'offre job_00001 et recommande les meilleurs candidats.", active_job_id="job_00001")
    assert p2 is not None and p2.workflow_name == "job_then_recommend"
    assert [s.tool_name for s in p2.steps] == ["get_job", "recommend_candidates"]

    # W3: Analyze -> Match
    p3 = build_execution_plan("Analyse ce candidat et calcule sa compatibilité avec cette offre.", active_candidate_id="cand_00001", active_job_id="job_00001")
    assert p3 is not None and p3.workflow_name == "analyze_then_match"
    assert [s.tool_name for s in p3.steps] == ["analyze_cv", "match_candidate"]

    # W4: Search -> Analyze -> Match
    p4 = build_execution_plan("Recherche des candidats pour cette offre, analyse les profils et présente leurs matchings.", active_job_id="job_00001")
    assert p4 is not None and p4.workflow_name == "search_analyze_match"
    assert [s.tool_name for s in p4.steps] == ["search_candidates", "analyze_cv", "match_candidate"]

    # W5: Recommend -> Interview (HITL pause)
    p5 = build_execution_plan("Recommande trois candidats puis prépare un entretien pour celui que je choisirai.", active_job_id="job_00001")
    assert p5 is not None and p5.workflow_name == "recommend_then_interview_hitl"
    assert p5.requires_human_confirmation is True
    assert p5.steps[1].requires_confirmation is True
    assert p5.steps[1].status == "awaiting_confirmation"


def test_validator_rejects_unauthorized_tool_and_cycles():
    with pytest.raises(ValueError, match="Unauthorized tool"):
        validate_execution_plan(
            ExecutionPlan(
                workflow_name="bad",
                steps=[PlanStep(step_id="s1", tool_name="drop_database")],
            )
        )

    with pytest.raises(ValueError, match="Cyclic dependency"):
        validate_execution_plan(
            ExecutionPlan(
                workflow_name="cycle",
                steps=[
                    PlanStep(step_id="s1", tool_name="get_job", depends_on=["s2"]),
                    PlanStep(step_id="s2", tool_name="list_jobs", depends_on=["s1"]),
                ],
            )
        )
