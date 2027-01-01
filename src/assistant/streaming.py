"""Structured, privacy-safe Server-Sent Events (SSE) contract for Live Agent Tracking.

Guarantees:
- Only emits observable execution milestones (never private LLM reasoning,
  system prompts, secrets, or raw CV payloads).
- Never reports a tool as completed before its real execution node finishes.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


StreamEventType = Literal[
    "request_started",
    "context_prepared",
    "planning_started",
    "planning_completed",
    "tool_started",
    "tool_completed",
    "tool_failed",
    "retrieval_started",
    "retrieval_completed",
    "document_retrieval_started",
    "document_retrieval_completed",
    "response_started",
    "response_token",
    "response_completed",
    "confirmation_required",
    "request_cancelled",
    "heartbeat",
    "error",
]

TOOL_MODULE_OWNERS: dict[str, str] = {
    "search_candidates": "Recherche candidats — Bilal (C2)",
    "analyze_cv": "Analyse CV — Yassir (C3)",
    "match_candidate": "Matching — Reda (C4)",
    "recommend_candidates": "Recommandations — Reda (C4)",
    "generate_interview": "Entretiens — Saad (C1)",
    "get_recruitment_status": "Suivi recrutement — Saad (C1)",
    "get_job": "Offres d'emploi — PostgreSQL / Saad (C1)",
    "list_jobs": "Offres d'emploi — PostgreSQL / Saad (C1)",
    "search_hr_documents": "Base documentaire RH — Aymane (C5)",
}

_FORBIDDEN_META_KEYS = {
    "prompt",
    "system_prompt",
    "reasoning",
    "chain_of_thought",
    "raw_cv",
    "resume_text",
    "secret",
    "token",
    "api_key",
    "password",
    "email",
    "phone",
}


class StreamEvent(BaseModel):
    """Canonical structured event emitted over SSE by `/api/assistant/chat/stream`."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    session_id: str | None = None
    seq: int = 0
    event_type: StreamEventType
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    )
    step: str | None = None
    tool_name: str | None = None
    module: str | None = None
    status: str = "running"
    duration_seconds: float | None = None
    generation_mode: str | None = None
    message: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


def sanitize_event_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Strip any sensitive or forbidden keys before serializing an SSE event."""
    if not metadata:
        return {}
    clean: dict[str, Any] = {}
    for key, val in metadata.items():
        lower = str(key).strip().lower()
        if lower in _FORBIDDEN_META_KEYS or any(f in lower for f in ("secret", "password", "api_key")):
            continue
        if isinstance(val, (str, int, float, bool)) or val is None:
            clean[key] = val
        elif isinstance(val, list):
            clean_list: list[Any] = []
            for v in val[:20]:
                if isinstance(v, (str, int, float, bool)) or v is None:
                    clean_list.append(v)
                elif isinstance(v, dict):
                    clean_list.append(sanitize_event_metadata(v))
            clean[key] = clean_list
        elif isinstance(val, dict):
            clean[key] = sanitize_event_metadata(val)
    return clean


def build_stream_event(
    *,
    request_id: str,
    event_type: StreamEventType,
    session_id: str | None = None,
    seq: int = 0,
    step: str | None = None,
    tool_name: str | None = None,
    status: str = "running",
    duration_seconds: float | None = None,
    generation_mode: str | None = None,
    message: str = "",
    metadata: dict[str, Any] | None = None,
) -> StreamEvent:
    module = TOOL_MODULE_OWNERS.get(tool_name) if tool_name else None
    return StreamEvent(
        request_id=request_id,
        session_id=session_id,
        seq=seq,
        event_type=event_type,
        step=step,
        tool_name=tool_name,
        module=module,
        status=status,
        duration_seconds=round(duration_seconds, 3) if duration_seconds is not None else None,
        generation_mode=generation_mode,
        message=message,
        metadata=sanitize_event_metadata(metadata),
    )


def format_sse(event: StreamEvent) -> str:
    """Serialize a StreamEvent into standard Server-Sent Events wire format."""
    payload = json.dumps(event.model_dump(), ensure_ascii=False)
    return f"event: {event.event_type}\ndata: {payload}\n\n"


def chunk_reply_for_streaming(reply: str, *, chunk_words: int = 6) -> list[str]:
    """Split a final verified reply into natural progressive display chunks."""
    if not reply:
        return []
    tokens = reply.split(" ")
    chunks: list[str] = []
    for i in range(0, len(tokens), max(1, chunk_words)):
        piece = " ".join(tokens[i : i + chunk_words])
        if i + chunk_words < len(tokens):
            piece += " "
        chunks.append(piece)
    return chunks
