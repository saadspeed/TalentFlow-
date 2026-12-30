"""Persistent, user-isolated conversational memory for TalentFlow AI (Phase 6).

Features:
- Strict user isolation: `session_id` alone NEVER grants access; every operation
  verifies ownership against the server-authenticated `user_id`.
- Bounded history window and approximate token/char budget for `num_ctx=2048`.
- Privacy-by-design: only `user` and `assistant` turns are stored (never `system`
  prompts, raw CV dumps, or sensitive tool payloads).
- TTL expiration and explicit retention purge (`purge_expired_sessions`).
- Portable PostgreSQL backend (`PostgresSessionStore`) + `InMemorySessionStore`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import psycopg
from pydantic import BaseModel, ConfigDict, Field

from src.assistant.adapters.postgres_adapter import default_postgres_connection


DEFAULT_SESSION_TTL_HOURS = 168  # 7 days retention policy
MAX_STORED_MESSAGE_CHARS = 1200
DEFAULT_HISTORY_CHAR_BUDGET = 2400  # ~600 tokens, leaving ample room in 2048 ctx

MIGRATION_UP_PATH = (
    Path(__file__).resolve().parents[2]
    / "database"
    / "migrations"
    / "001_assistant_sessions_up.sql"
)


class SessionAccessDeniedError(PermissionError):
    """Raised when a user attempts to access or modify another user's session."""


class SessionNotFoundError(KeyError):
    """Raised when a requested session does not exist or has expired."""


class SessionRecord(BaseModel):
    """Structured state of one recruiter's assistant conversation session."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    user_id: str
    active_candidate_id: str | None = None
    active_job_id: str | None = None
    context_summary: str | None = None
    messages: list[dict[str, str]] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime
    expires_at: datetime


def sanitize_history_messages(
    raw_history: list[dict[str, Any]] | None,
    max_messages: int = 10,
    max_chars_total: int = DEFAULT_HISTORY_CHAR_BUDGET,
) -> list[dict[str, str]]:
    """Keep only valid user/assistant turns, stripping any client-injected system roles."""
    if not raw_history:
        return []

    filtered: list[dict[str, str]] = []
    for item in raw_history:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            # Never accept arbitrary 'system' or 'tool' messages from client history
            continue
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        if len(content) > MAX_STORED_MESSAGE_CHARS:
            content = content[: MAX_STORED_MESSAGE_CHARS - 3] + "..."
        filtered.append({"role": role, "content": content})

    # Apply bounded message count + character/token budget from most recent backwards
    recent = filtered[-max_messages:]
    bounded: list[dict[str, str]] = []
    used_chars = 0
    for msg in reversed(recent):
        cost = len(msg["content"])
        if bounded and used_chars + cost > max_chars_total:
            break
        bounded.append(msg)
        used_chars += cost
    bounded.reverse()
    return bounded


class SessionStore(ABC):
    """Abstract persistent store for isolated recruiter sessions."""

    @abstractmethod
    def create_session(
        self,
        user_id: str,
        session_id: str | None = None,
        ttl_hours: int = DEFAULT_SESSION_TTL_HOURS,
    ) -> SessionRecord:
        """Create a new session owned by `user_id`."""

    @abstractmethod
    def get_session(
        self,
        session_id: str,
        user_id: str,
        max_messages: int = 10,
    ) -> SessionRecord:
        """Retrieve a session if owned by `user_id` and not expired."""

    @abstractmethod
    def append_turn(
        self,
        session_id: str,
        user_id: str,
        user_message: str,
        assistant_reply: str,
        active_candidate_id: str | None = None,
        active_job_id: str | None = None,
    ) -> SessionRecord:
        """Persist a completed user/assistant turn and update active entities."""

    @abstractmethod
    def delete_session(self, session_id: str, user_id: str) -> bool:
        """Delete a session owned by `user_id`."""

    @abstractmethod
    def list_sessions(self, user_id: str, limit: int = 20) -> list[SessionRecord]:
        """List non-expired sessions owned by `user_id`."""

    @abstractmethod
    def purge_expired_sessions(self) -> int:
        """Delete all expired sessions (data retention policy)."""


class InMemorySessionStore(SessionStore):
    """Thread-safe-enough in-memory session store for unit tests and local fallback."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionRecord] = {}

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def create_session(
        self,
        user_id: str,
        session_id: str | None = None,
        ttl_hours: int = DEFAULT_SESSION_TTL_HOURS,
    ) -> SessionRecord:
        if not user_id or not user_id.strip():
            raise ValueError("Authenticated user_id is required.")
        sid = session_id or f"sess_{uuid4().hex[:16]}"
        if sid in self._sessions and self._sessions[sid].user_id != user_id:
            raise SessionAccessDeniedError("Session belongs to another user.")
        now = self._now()
        record = SessionRecord(
            session_id=sid,
            user_id=user_id,
            created_at=now,
            updated_at=now,
            expires_at=now + timedelta(hours=ttl_hours),
        )
        self._sessions[sid] = record
        return record

    def get_session(
        self,
        session_id: str,
        user_id: str,
        max_messages: int = 10,
    ) -> SessionRecord:
        rec = self._sessions.get(session_id)
        if rec is None:
            raise SessionNotFoundError(f"Session '{session_id}' not found.")
        if rec.user_id != user_id:
            raise SessionAccessDeniedError("Unauthorized access to another user's session.")
        if rec.expires_at <= self._now():
            del self._sessions[session_id]
            raise SessionNotFoundError(f"Session '{session_id}' has expired.")

        trimmed = sanitize_history_messages(rec.messages, max_messages=max_messages)
        return rec.model_copy(update={"messages": trimmed})

    def append_turn(
        self,
        session_id: str,
        user_id: str,
        user_message: str,
        assistant_reply: str,
        active_candidate_id: str | None = None,
        active_job_id: str | None = None,
    ) -> SessionRecord:
        rec = self.get_session(session_id, user_id, max_messages=50)
        now = self._now()
        updated_messages = sanitize_history_messages(
            [
                *rec.messages,
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_reply},
            ],
            max_messages=50,
            max_chars_total=20000,
        )
        updated = rec.model_copy(
            update={
                "messages": updated_messages,
                "active_candidate_id": active_candidate_id or rec.active_candidate_id,
                "active_job_id": active_job_id or rec.active_job_id,
                "updated_at": now,
            }
        )
        self._sessions[session_id] = updated
        return updated

    def delete_session(self, session_id: str, user_id: str) -> bool:
        rec = self._sessions.get(session_id)
        if rec is None:
            return False
        if rec.user_id != user_id:
            raise SessionAccessDeniedError("Unauthorized deletion of another user's session.")
        del self._sessions[session_id]
        return True

    def list_sessions(self, user_id: str, limit: int = 20) -> list[SessionRecord]:
        now = self._now()
        owned = [
            rec
            for rec in self._sessions.values()
            if rec.user_id == user_id and rec.expires_at > now
        ]
        owned.sort(key=lambda r: r.updated_at, reverse=True)
        return owned[:limit]

    def purge_expired_sessions(self) -> int:
        now = self._now()
        expired = [sid for sid, rec in self._sessions.items() if rec.expires_at <= now]
        for sid in expired:
            del self._sessions[sid]
        return len(expired)


class PostgresSessionStore(SessionStore):
    """PostgreSQL-backed persistent session store using parameterized queries."""

    def __init__(
        self,
        connection_factory: Callable[[], Any] | None = None,
        database_url: str | None = None,
    ) -> None:
        self._database_url = database_url
        self._connection_factory = connection_factory or (
            lambda: default_postgres_connection(self._database_url)
        )

    def ensure_schema(self) -> None:
        """Apply the idempotent UP migration if session tables do not exist yet."""
        sql = MIGRATION_UP_PATH.read_text(encoding="utf-8")
        with self._connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
            conn.commit()

    def create_session(
        self,
        user_id: str,
        session_id: str | None = None,
        ttl_hours: int = DEFAULT_SESSION_TTL_HOURS,
    ) -> SessionRecord:
        if not user_id or not user_id.strip():
            raise ValueError("Authenticated user_id is required.")
        sid = session_id or f"sess_{uuid4().hex[:16]}"
        now = datetime.now(timezone.utc)
        expires = now + timedelta(hours=ttl_hours)

        with self._connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT user_id FROM assistant_sessions WHERE session_id = %s",
                    (sid,),
                )
                existing = cur.fetchone()
                if existing is not None:
                    if existing["user_id"] != user_id:
                        raise SessionAccessDeniedError("Session belongs to another user.")
                    return self.get_session(sid, user_id)

                cur.execute(
                    """
                    INSERT INTO assistant_sessions
                        (session_id, user_id, created_at, updated_at, expires_at)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (sid, user_id, now, now, expires),
                )
            conn.commit()

        return SessionRecord(
            session_id=sid,
            user_id=user_id,
            created_at=now,
            updated_at=now,
            expires_at=expires,
        )

    def get_session(
        self,
        session_id: str,
        user_id: str,
        max_messages: int = 10,
    ) -> SessionRecord:
        now = datetime.now(timezone.utc)
        with self._connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT session_id, user_id, active_candidate_id, active_job_id,
                           context_summary, created_at, updated_at, expires_at
                    FROM assistant_sessions
                    WHERE session_id = %s
                    """,
                    (session_id,),
                )
                row = cur.fetchone()
                if row is None:
                    raise SessionNotFoundError(f"Session '{session_id}' not found.")
                if row["user_id"] != user_id:
                    raise SessionAccessDeniedError(
                        "Unauthorized access to another user's session."
                    )
                if row["expires_at"] <= now:
                    cur.execute(
                        "DELETE FROM assistant_sessions WHERE session_id = %s AND user_id = %s",
                        (session_id, user_id),
                    )
                    conn.commit()
                    raise SessionNotFoundError(f"Session '{session_id}' has expired.")

                cur.execute(
                    """
                    SELECT role, content
                    FROM assistant_messages
                    WHERE session_id = %s
                    ORDER BY message_id DESC
                    LIMIT %s
                    """,
                    (session_id, max_messages),
                )
                msg_rows = list(reversed(cur.fetchall()))

        trimmed = sanitize_history_messages(msg_rows, max_messages=max_messages)
        return SessionRecord(
            session_id=row["session_id"],
            user_id=row["user_id"],
            active_candidate_id=row.get("active_candidate_id"),
            active_job_id=row.get("active_job_id"),
            context_summary=row.get("context_summary"),
            messages=trimmed,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
        )

    def append_turn(
        self,
        session_id: str,
        user_id: str,
        user_message: str,
        assistant_reply: str,
        active_candidate_id: str | None = None,
        active_job_id: str | None = None,
    ) -> SessionRecord:
        existing = self.get_session(session_id, user_id, max_messages=10)
        now = datetime.now(timezone.utc)
        u_clean = user_message.strip()[:MAX_STORED_MESSAGE_CHARS]
        a_clean = assistant_reply.strip()[:MAX_STORED_MESSAGE_CHARS]

        with self._connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO assistant_messages (session_id, role, content, created_at)
                    VALUES (%s, 'user', %s, %s), (%s, 'assistant', %s, %s)
                    """,
                    (session_id, u_clean, now, session_id, a_clean, now),
                )
                cur.execute(
                    """
                    UPDATE assistant_sessions
                    SET active_candidate_id = COALESCE(%s, active_candidate_id),
                        active_job_id = COALESCE(%s, active_job_id),
                        updated_at = %s
                    WHERE session_id = %s AND user_id = %s
                    """,
                    (active_candidate_id, active_job_id, now, session_id, user_id),
                )
            conn.commit()

        return self.get_session(session_id, user_id, max_messages=10)

    def delete_session(self, session_id: str, user_id: str) -> bool:
        with self._connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT user_id FROM assistant_sessions WHERE session_id = %s",
                    (session_id,),
                )
                row = cur.fetchone()
                if row is None:
                    return False
                if row["user_id"] != user_id:
                    raise SessionAccessDeniedError(
                        "Unauthorized deletion of another user's session."
                    )
                cur.execute(
                    "DELETE FROM assistant_sessions WHERE session_id = %s AND user_id = %s",
                    (session_id, user_id),
                )
            conn.commit()
            return True

    def list_sessions(self, user_id: str, limit: int = 20) -> list[SessionRecord]:
        now = datetime.now(timezone.utc)
        with self._connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT session_id, user_id, active_candidate_id, active_job_id,
                           context_summary, created_at, updated_at, expires_at
                    FROM assistant_sessions
                    WHERE user_id = %s AND expires_at > %s
                    ORDER BY updated_at DESC
                    LIMIT %s
                    """,
                    (user_id, now, limit),
                )
                rows = cur.fetchall()
        return [
            SessionRecord(
                session_id=r["session_id"],
                user_id=r["user_id"],
                active_candidate_id=r.get("active_candidate_id"),
                active_job_id=r.get("active_job_id"),
                context_summary=r.get("context_summary"),
                messages=[],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                expires_at=r["expires_at"],
            )
            for r in rows
        ]

    def purge_expired_sessions(self) -> int:
        now = datetime.now(timezone.utc)
        with self._connection_factory() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM assistant_sessions WHERE expires_at <= %s",
                    (now,),
                )
                deleted = cur.rowcount or 0
            conn.commit()
            return int(deleted)
