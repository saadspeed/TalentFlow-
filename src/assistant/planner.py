"""Deterministic, bounded multi-tool workflow planner for TalentFlow AI (C5 — Phase 4).

Guarantees:
- Simple single-tool requests bypass planning (`build_execution_plan` returns `None`)
  so zero extra LLM inference is added on CPU.
- Every planned tool is checked against the canonical whitelist.
- Dependency graphs are validated (no missing parents, no cycles).
- Human-in-the-loop (HITL) pause is set whenever a workflow requires human choice
  (e.g., selecting which recommended candidate gets an interview guide).
- Never invents `candidate_id` or `job_id`.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


ALLOWED_TOOLS = {
    "search_candidates",
    "analyze_cv",
    "match_candidate",
    "recommend_candidates",
    "generate_interview",
    "get_job",
    "list_jobs",
    "get_recruitment_status",
    "search_hr_documents",
}

StepStatus = Literal["pending", "running", "completed", "failed", "awaiting_confirmation", "skipped"]

_SEARCH_RE = re.compile(r"\b(trouve\w*|cherche\w*|recherche\w*|find|search)\b", re.IGNORECASE)
_ANALYZE_RE = re.compile(r"\b(analy[sz]\w*|cv|profil\w*|resume|profile)\b", re.IGNORECASE)
_MATCH_RE = re.compile(r"\b(match\w*|compatibilit[ée]|compar\w*|score\w*)\b", re.IGNORECASE)
_RECOMMEND_RE = re.compile(r"\b(recommand\w*|recommend\w*|meilleur\w*\s+candidat\w*|top\s+candidate\w*)\b", re.IGNORECASE)
_JOB_RE = re.compile(r"\b(job_[0-9]{5}|offre|poste|job|offer)\b", re.IGNORECASE)
_INTERVIEW_RE = re.compile(r"\b(entretien\w*|interview\w*|questions?\s+d['’]entretien)\b", re.IGNORECASE)
_HUMAN_CHOICE_RE = re.compile(r"\b(que\s+je\s+choisir\w*|mon\s+choix|i\s+choose|which\s+one|celui\s+que)\b", re.IGNORECASE)
_FIRST_RE = re.compile(r"\b(premier\w*|premi[èe]re\w*|1er|first)\b", re.IGNORECASE)


class PlanStep(BaseModel):
    """One bounded, dependency-aware step inside a multi-tool execution plan."""

    model_config = ConfigDict(extra="forbid")

    step_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    result_ref: str | None = None
    requires_confirmation: bool = False
    status: StepStatus = "pending"
    error_message: str | None = None


class ExecutionPlan(BaseModel):
    """Validated multi-tool workflow plan attached to an AgentState."""

    model_config = ConfigDict(extra="forbid")

    workflow_name: str
    steps: list[PlanStep] = Field(default_factory=list)
    requires_human_confirmation: bool = False
    max_steps: int = 5


def validate_execution_plan(plan: ExecutionPlan) -> ExecutionPlan:
    """Validate tool whitelist, step limit, dependency existence, and acyclicity."""
    if len(plan.steps) > plan.max_steps:
        raise ValueError(f"Execution plan exceeds max_steps ({plan.max_steps}).")

    ids = [s.step_id for s in plan.steps]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate step_id in execution plan.")
    id_set = set(ids)

    deps_map: dict[str, list[str]] = {}
    for step in plan.steps:
        if step.tool_name not in ALLOWED_TOOLS:
            raise ValueError(f"Unauthorized tool '{step.tool_name}' in plan.")
        for dep in step.depends_on:
            if dep not in id_set:
                raise ValueError(f"Step '{step.step_id}' depends on unknown step '{dep}'.")
        deps_map[step.step_id] = list(step.depends_on)

    # Cycle detection (DFS 3-color)
    color: dict[str, int] = {sid: 0 for sid in ids}

    def _visit(node: str) -> None:
        color[node] = 1
        for nxt in deps_map.get(node, []):
            if color[nxt] == 1:
                raise ValueError("Cyclic dependency detected in execution plan.")
            if color[nxt] == 0:
                _visit(nxt)
        color[node] = 2

    for sid in ids:
        if color[sid] == 0:
            _visit(sid)

    return plan


def build_execution_plan(
    user_message: str,
    *,
    active_candidate_id: str | None = None,
    active_job_id: str | None = None,
    max_steps: int = 5,
) -> ExecutionPlan | None:
    """Detect structured multi-tool workflows deterministically.

    Returns `None` for simple single-tool prompts so no extra planning cost is added.
    """
    text = (user_message or "").strip()
    if not text:
        return None

    has_search = bool(_SEARCH_RE.search(text))
    has_analyze = bool(_ANALYZE_RE.search(text))
    has_match = bool(_MATCH_RE.search(text))
    has_recommend = bool(_RECOMMEND_RE.search(text))
    has_job = bool(_JOB_RE.search(text)) or bool(active_job_id)
    has_interview = bool(_INTERVIEW_RE.search(text))
    has_human_choice = bool(_HUMAN_CHOICE_RE.search(text))

    # Workflow 5: Recommend -> Prepare interview for human-selected candidate (HITL)
    if has_recommend and has_interview:
        job_args = {"job_id": active_job_id} if active_job_id else {}
        return validate_execution_plan(
            ExecutionPlan(
                workflow_name="recommend_then_interview_hitl",
                requires_human_confirmation=True,
                max_steps=max_steps,
                steps=[
                    PlanStep(step_id="step_1", tool_name="recommend_candidates", arguments=job_args),
                    PlanStep(
                        step_id="step_2",
                        tool_name="generate_interview",
                        arguments=job_args,
                        depends_on=["step_1"],
                        result_ref="user_selected_candidate_id",
                        requires_confirmation=True,
                        status="awaiting_confirmation" if has_human_choice or not active_candidate_id else "pending",
                    ),
                ],
            )
        )

    # Workflow 4: Search -> Analyze -> Match
    if has_search and has_analyze and has_match:
        job_args = {"job_id": active_job_id} if active_job_id else {}
        return validate_execution_plan(
            ExecutionPlan(
                workflow_name="search_analyze_match",
                max_steps=max_steps,
                steps=[
                    PlanStep(step_id="step_1", tool_name="search_candidates"),
                    PlanStep(
                        step_id="step_2",
                        tool_name="analyze_cv",
                        depends_on=["step_1"],
                        result_ref="step_1.results[0].candidate_id",
                    ),
                    PlanStep(
                        step_id="step_3",
                        tool_name="match_candidate",
                        arguments=job_args,
                        depends_on=["step_1", "step_2"],
                        result_ref="step_1.results[0].candidate_id",
                    ),
                ],
            )
        )

    # Workflow 1: Search -> Analyze first (S4 preserved)
    if has_search and has_analyze and _FIRST_RE.search(text):
        return validate_execution_plan(
            ExecutionPlan(
                workflow_name="search_then_analyze_s4",
                max_steps=max_steps,
                steps=[
                    PlanStep(step_id="step_1", tool_name="search_candidates"),
                    PlanStep(
                        step_id="step_2",
                        tool_name="analyze_cv",
                        depends_on=["step_1"],
                        result_ref="step_1.results[0].candidate_id",
                    ),
                ],
            )
        )

    # Workflow 2: Get job -> Recommend candidates
    if has_job and has_recommend and re.search(r"\b(r[ée]cup[èe]re|affiche|d[ée]tails?|get|fetch|job_[0-9]{5})\b", text, re.IGNORECASE):
        job_args = {"job_id": active_job_id} if active_job_id else {}
        return validate_execution_plan(
            ExecutionPlan(
                workflow_name="job_then_recommend",
                max_steps=max_steps,
                steps=[
                    PlanStep(step_id="step_1", tool_name="get_job", arguments=job_args),
                    PlanStep(
                        step_id="step_2",
                        tool_name="recommend_candidates",
                        arguments=job_args,
                        depends_on=["step_1"],
                        result_ref="step_1.job_id",
                    ),
                ],
            )
        )

    # Workflow 3: Analyze -> Match
    if has_analyze and has_match:
        cand_args = {"candidate_id": active_candidate_id} if active_candidate_id else {}
        job_args = {"job_id": active_job_id} if active_job_id else {}
        return validate_execution_plan(
            ExecutionPlan(
                workflow_name="analyze_then_match",
                max_steps=max_steps,
                steps=[
                    PlanStep(step_id="step_1", tool_name="analyze_cv", arguments=cand_args),
                    PlanStep(
                        step_id="step_2",
                        tool_name="match_candidate",
                        arguments={**cand_args, **job_args},
                        depends_on=["step_1"],
                        result_ref="step_1.candidate_id",
                    ),
                ],
            )
        )

    return None
