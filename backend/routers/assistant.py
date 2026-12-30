"""FastAPI router for TalentFlow AI Assistant (Module 7 — Phase 7).

Compatible with `frontend/src/pages/Assistant.jsx` (`POST /api/assistant/chat`)
while adding persistent user-isolated sessions, concurrency limiting, strict
input validation, server-side identity enforcement, and privacy-safe MLflow
observability.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
import threading
from time import perf_counter
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, status
import psycopg
from pydantic import BaseModel, ConfigDict, Field

from mlops.config import config as mlops_config
from mlops.tracking import TrackingManager, get_tracking_manager
from src.assistant.agent import TalentFlowAgent
from src.assistant.config import config as assistant_config
from src.assistant.memory import (
    PostgresSessionStore,
    SessionAccessDeniedError,
    SessionNotFoundError,
    SessionStore,
    sanitize_history_messages,
)


router = APIRouter(prefix="/api/assistant", tags=["Assistant IA"])

MAX_CONCURRENT_INFERENCES = max(
    1, int(os.getenv("ASSISTANT_MAX_CONCURRENT_INFERENCES", "1"))
)
CONCURRENCY_WAIT_SECONDS = float(
    os.getenv("ASSISTANT_CONCURRENCY_WAIT_SECONDS", "5.0")
)
_inference_semaphore = threading.Semaphore(MAX_CONCURRENT_INFERENCES)


# ---------------------------------------------------------------------------
# Server-side Identity / Auth (injectable for tests, strict in production)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuthenticatedRecruiter:
    """Server-determined recruiter identity (never read from request body)."""

    user_id: str
    role: str = "recruiter"


def get_current_recruiter(
    x_recruiter_id: str | None = Header(default=None, alias="X-Recruiter-Id"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> AuthenticatedRecruiter:
    """Resolve authenticated recruiter identity on the server side."""
    expected_token = os.getenv("ASSISTANT_API_TOKEN", "").strip()
    env = os.getenv("MLOPS_ENVIRONMENT", mlops_config.environment).strip().lower()

    if expected_token:
        bearer = (authorization or "").strip()
        if bearer != f"Bearer {expected_token}":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required for assistant endpoints.",
            )
    elif env == "production":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Assistant authentication must be configured in production.",
        )

    uid = (x_recruiter_id or "").strip()
    if not uid:
        if env == "production":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authenticated recruiter identity header is required.",
            )
        uid = "dev_recruiter"

    if len(uid) > 64:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid recruiter identifier.",
        )

    return AuthenticatedRecruiter(user_id=uid, role="recruiter")


# ---------------------------------------------------------------------------
# Pydantic Schemas (extra="forbid" prevents body role/user_id spoofing)
# ---------------------------------------------------------------------------


class ChatHistoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1, max_length=20)
    content: str = Field(min_length=1, max_length=2000)


class AssistantChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatHistoryItem] = Field(default_factory=list, max_length=20)
    session_id: str | None = Field(default=None, min_length=1, max_length=64)


class AssistantChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reply: str
    sources: list[dict[str, str]] = Field(default_factory=list)
    session_id: str
    status: str
    active_candidate_id: str | None = None
    active_job_id: str | None = None
    tool_calls_used: list[str] = Field(default_factory=list)
    latency_seconds: float
    model: str


class SessionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    active_candidate_id: str | None = None
    active_job_id: str | None = None
    updated_at: str
    expires_at: str


class SessionListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sessions: list[SessionSummary]


# ---------------------------------------------------------------------------
# Dependency Providers (overridable in unit tests via app.dependency_overrides)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_assistant_agent() -> TalentFlowAgent:
    return TalentFlowAgent(
        track_mlflow=False,
        fast_path_unavailable=True,
        fast_path_greetings=True,
        fast_path_factual_read=True,
    )


@lru_cache(maxsize=1)
def get_session_store() -> SessionStore:
    return PostgresSessionStore()


def get_tracker() -> TrackingManager:
    return get_tracking_manager()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/health")
def assistant_health(
    agent: TalentFlowAgent = Depends(get_assistant_agent),
    tracker: TrackingManager = Depends(get_tracker),
) -> dict[str, Any]:
    """Check health of Ollama LLM, MLflow tracking, and tool adapter statuses."""
    llm_status = agent.llm_manager.health_check()
    mlflow_status = tracker.health_check()
    adapters_status = agent.adapters.list_statuses()

    overall = "ready" if llm_status.get("status") == "ready" else "degraded"
    return {
        "status": overall,
        "ollama_available": bool(llm_status.get("ollama_available")),
        "model": llm_status.get("model", assistant_config.model_name),
        "model_installed": llm_status.get("model_installed"),
        "mlflow_available": bool(mlflow_status.get("mlflow_available")),
        "adapters": adapters_status,
    }


@router.post("/chat", response_model=AssistantChatResponse)
def assistant_chat(
    payload: AssistantChatRequest,
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    agent: TalentFlowAgent = Depends(get_assistant_agent),
    store: SessionStore = Depends(get_session_store),
    tracker: TrackingManager = Depends(get_tracker),
) -> AssistantChatResponse:
    """Process one recruiter message through the LangGraph assistant."""
    api_start = perf_counter()

    # 1. Load or create user-isolated persistent session
    session_record = None
    memory_used = 0
    prior_candidate_id: str | None = None
    prior_job_id: str | None = None
    effective_history: list[dict[str, str]] = []

    try:
        if payload.session_id:
            try:
                session_record = store.get_session(
                    payload.session_id,
                    user_id=recruiter.user_id,
                    max_messages=assistant_config.max_history_messages,
                )
                memory_used = 1
            except SessionNotFoundError:
                session_record = store.create_session(
                    user_id=recruiter.user_id,
                    session_id=payload.session_id,
                )
        else:
            session_record = store.create_session(user_id=recruiter.user_id)

        prior_candidate_id = session_record.active_candidate_id
        prior_job_id = session_record.active_job_id
        if session_record.messages:
            effective_history = list(session_record.messages)
    except SessionAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to this conversation session.",
        )
    except (psycopg.Error, OSError, ValueError):
        # Graceful degradation if PostgreSQL session store is temporarily down
        session_record = None

    # Merge sanitized client history only when no server history exists yet
    if not effective_history and payload.history:
        effective_history = sanitize_history_messages(
            [item.model_dump() for item in payload.history],
            max_messages=assistant_config.max_history_messages,
        )

    # 2. Enforce concurrency limit to protect local CPU/RAM
    acquired = _inference_semaphore.acquire(timeout=CONCURRENCY_WAIT_SECONDS)
    if not acquired:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Assistant inference queue is busy. Please retry shortly.",
        )

    try:
        agent_res = agent.invoke(
            message=payload.message,
            history=effective_history,
            conversation_id=session_record.session_id if session_record else payload.session_id,
            active_candidate_id=prior_candidate_id,
            active_job_id=prior_job_id,
        )
    finally:
        _inference_semaphore.release()

    # 3. Persist completed turn safely
    session_id = session_record.session_id if session_record else agent_res.conversation_id
    if session_record is not None:
        try:
            store.append_turn(
                session_id=session_record.session_id,
                user_id=recruiter.user_id,
                user_message=payload.message,
                assistant_reply=agent_res.reply,
                active_candidate_id=agent_res.active_candidate_id,
                active_job_id=agent_res.active_job_id,
            )
        except (psycopg.Error, OSError, SessionNotFoundError):
            pass

    api_latency = round(perf_counter() - api_start, 3)

    # 4. Privacy-safe MLflow observability (never blocks response)
    tracker.log_agent_run(
        metrics={
            "api_response_time_seconds": api_latency,
            "agent_latency_seconds": agent_res.latency_seconds,
            "agent_tool_calls_count": len(agent_res.tool_calls_used),
            "agent_error_count": 1 if agent_res.error_type else 0,
            "agent_timeout_count": 1 if agent_res.error_type == "timeout" else 0,
            "agent_service_failure_count": 1 if agent_res.error_type == "ollama_error" else 0,
            "agent_unavailable_tool_count": agent_res.unavailable_tool_count,
            "agent_validation_error_count": agent_res.validation_error_count,
            "agent_blocked_count": 1 if agent_res.blocked else 0,
            "agent_memory_used": memory_used,
            "input_tokens": agent_res.input_tokens,
            "output_tokens": agent_res.output_tokens,
        },
        model_name=agent_res.model,
        model_config=agent.config,
        status_label=agent_res.status,
    )

    return AssistantChatResponse(
        reply=agent_res.reply,
        sources=agent_res.sources,
        session_id=session_id,
        status=agent_res.status,
        active_candidate_id=agent_res.active_candidate_id,
        active_job_id=agent_res.active_job_id,
        tool_calls_used=agent_res.tool_calls_used,
        latency_seconds=api_latency,
        model=agent_res.model,
    )


@router.get("/sessions", response_model=SessionListResponse)
def list_assistant_sessions(
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    store: SessionStore = Depends(get_session_store),
) -> SessionListResponse:
    """List non-expired sessions owned by the authenticated recruiter."""
    try:
        records = store.list_sessions(user_id=recruiter.user_id)
    except (psycopg.Error, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session storage is currently unavailable.",
        )

    return SessionListResponse(
        sessions=[
            SessionSummary(
                session_id=r.session_id,
                active_candidate_id=r.active_candidate_id,
                active_job_id=r.active_job_id,
                updated_at=r.updated_at.isoformat(),
                expires_at=r.expires_at.isoformat(),
            )
            for r in records
        ]
    )


@router.delete("/sessions/{session_id}")
def delete_assistant_session(
    session_id: str,
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    store: SessionStore = Depends(get_session_store),
) -> dict[str, Any]:
    """Delete a session owned by the authenticated recruiter."""
    try:
        deleted = store.delete_session(session_id=session_id, user_id=recruiter.user_id)
    except SessionAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to delete this session.",
        )
    except (psycopg.Error, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session storage is currently unavailable.",
        )

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found.",
        )
    return {"session_id": session_id, "deleted": True}
