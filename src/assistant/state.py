"""Structured state and response contracts for the TalentFlow AI LangGraph agent."""

from __future__ import annotations

from typing import Any, Literal, TypedDict
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


AgentStatus = Literal[
    "running",
    "completed",
    "blocked",
    "clarification_needed",
    "limit_reached",
    "error",
]


class AgentState(TypedDict, total=False):
    """Typed LangGraph state isolated per conversation execution."""

    conversation_id: str
    messages: list[Any]
    user_language: str

    # Deterministic entity tracking
    active_candidate_id: str | None
    active_job_id: str | None
    candidate_mentions: list[str]
    job_mentions: list[str]

    # Tool-calling pipeline
    pending_tool_calls: list[dict[str, Any]]
    validated_tool_calls: list[dict[str, Any]]
    pending_chained_action: str | None
    execution_plan: dict[str, Any] | None
    pending_confirmation: dict[str, Any] | None
    memory_context: dict[str, Any] | None
    generation_mode: str | None
    tool_calls_count: int
    tool_calls_used: list[str]
    tool_results: list[dict[str, Any]]
    sources: list[dict[str, str]]

    # Counters & observability
    validation_error_count: int
    unavailable_tool_count: int
    input_tokens: int
    output_tokens: int
    inference_count: int
    timing_breakdown: dict[str, float]

    # Guardrail / clarification / error control flow
    blocked: bool
    blocked_reason: str | None
    clarification_needed: bool
    clarification_message: str | None
    status: AgentStatus
    error: str | None
    error_type: str | None
    final_response: str


class AgentResponse(BaseModel):
    """Stable, FastAPI-independent response returned by `TalentFlowAgent.invoke()`."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    reply: str
    status: AgentStatus
    model: str
    active_candidate_id: str | None = None
    active_job_id: str | None = None
    tool_calls_used: list[str] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[dict[str, str]] = Field(default_factory=list)
    blocked: bool = False
    blocked_reason: str | None = None
    clarification_needed: bool = False
    error: str | None = None
    error_type: str | None = None
    latency_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    validation_error_count: int = 0
    unavailable_tool_count: int = 0
    mlflow_run_id: str | None = None
    timing_breakdown: dict[str, float] = Field(default_factory=dict)


def create_initial_state(
    messages: list[Any],
    conversation_id: str | None = None,
    active_candidate_id: str | None = None,
    active_job_id: str | None = None,
    user_language: str = "fr",
) -> AgentState:
    """Create a fresh, isolated initial AgentState for one agent execution."""
    return AgentState(
        conversation_id=conversation_id or f"conv_{uuid4().hex[:12]}",
        messages=list(messages),
        user_language=user_language,
        active_candidate_id=active_candidate_id,
        active_job_id=active_job_id,
        candidate_mentions=[active_candidate_id] if active_candidate_id else [],
        job_mentions=[active_job_id] if active_job_id else [],
        pending_tool_calls=[],
        validated_tool_calls=[],
        pending_chained_action=None,
        execution_plan=None,
        pending_confirmation=None,
        memory_context=None,
        generation_mode=None,
        tool_calls_count=0,
        tool_calls_used=[],
        tool_results=[],
        sources=[],
        validation_error_count=0,
        unavailable_tool_count=0,
        input_tokens=0,
        output_tokens=0,
        inference_count=0,
        timing_breakdown={
            "model_load_seconds": 0.0,
            "prompt_eval_seconds": 0.0,
            "first_inference_seconds": 0.0,
            "tool_execution_seconds": 0.0,
            "second_inference_seconds": 0.0,
        },
        blocked=False,
        blocked_reason=None,
        clarification_needed=False,
        clarification_message=None,
        status="running",
        error=None,
        error_type=None,
        final_response="",
    )
