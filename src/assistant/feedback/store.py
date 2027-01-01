"""Dedicated, non-destructive SQLite feedback store with idempotent upsert & ownership verification.

Guarantees:
- Zero modification to the shared PostgreSQL database used by teammates.
- Strict user isolation (`user_id` stored on every row; updates require matching owner).
- Records authoritative server-side response metadata so feedback cannot spoof
  latency or target another user's response.
- Idempotent upsert on `(user_id, session_id, response_id)` so modifying a vote
  never creates duplicate votes.
- Optional recruiter comments are stored locally only and NEVER forwarded to MLflow.
- Returns `satisfaction_rate = None` when zero feedbacks exist (never invents fake rates).
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import threading
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


FeedbackCategory = Literal[
    "wrong_tool",
    "incorrect_result",
    "incomplete_response",
    "too_slow",
    "context_misunderstood",
    "missing_source",
    "other",
]

FEEDBACK_CATEGORIES: dict[str, str] = {
    "wrong_tool": "Mauvais outil sélectionné",
    "incorrect_result": "Résultat incorrect",
    "incomplete_response": "Réponse incomplète",
    "too_slow": "Réponse trop lente",
    "context_misunderstood": "Contexte mal compris",
    "missing_source": "Source manquante",
    "other": "Autre",
}


def _default_db_path() -> Path:
    raw = os.getenv("ASSISTANT_FEEDBACK_DB_PATH", "").strip()
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parents[3] / "data" / "assistant_feedback.db"


class FeedbackRecord(BaseModel):
    """Persisted single recruiter rating for one assistant response."""

    model_config = ConfigDict(extra="forbid")

    response_id: str
    session_id: str
    user_id: str
    helpful: bool
    category: FeedbackCategory | None = None
    comment: str | None = None
    tool_used: str | None = None
    latency_seconds: float | None = None
    model_name: str | None = None
    prompt_version: str | None = None
    hardware_profile: str | None = None
    updated_at: str
    is_update: bool = False


class FeedbackSummary(BaseModel):
    """Anonymized aggregate feedback metrics safe to log into MLflow."""

    model_config = ConfigDict(extra="forbid")

    total_count: int
    positive_count: int
    negative_count: int
    satisfaction_rate: float | None = None
    mean_latency_seconds: float | None = None
    by_category: dict[str, int] = Field(default_factory=dict)
    by_tool: dict[str, int] = Field(default_factory=dict)


class FeedbackStore:
    """Thread-safe SQLite store supporting upsert, ownership checks, summaries, and deletion."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else _default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS assistant_feedback (
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    response_id TEXT NOT NULL,
                    helpful INTEGER NOT NULL,
                    category TEXT,
                    comment TEXT,
                    tool_used TEXT,
                    latency_seconds REAL,
                    model_name TEXT,
                    prompt_version TEXT,
                    hardware_profile TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, session_id, response_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS assistant_response_meta (
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    response_id TEXT NOT NULL,
                    tool_used TEXT,
                    latency_seconds REAL,
                    model_name TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, session_id, response_id)
                )
                """
            )
            conn.commit()

    def register_response(
        self,
        *,
        user_id: str,
        session_id: str,
        response_id: str,
        tool_used: str | None = None,
        latency_seconds: float | None = None,
        model_name: str | None = None,
    ) -> None:
        """Record authoritative server-side response metadata for ownership checks."""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO assistant_response_meta (
                    user_id, session_id, response_id, tool_used, latency_seconds, model_name, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, session_id, response_id, tool_used, latency_seconds, model_name, now),
            )
            conn.commit()

    def get_response_meta(
        self,
        *,
        user_id: str,
        session_id: str,
        response_id: str,
    ) -> dict[str, object] | None:
        """Verify ownership and retrieve server-recorded metadata for a response."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT tool_used, latency_seconds, model_name
                FROM assistant_response_meta
                WHERE user_id = ? AND session_id = ? AND response_id = ?
                """,
                (user_id, session_id, response_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "tool_used": row["tool_used"],
            "latency_seconds": row["latency_seconds"],
            "model_name": row["model_name"],
        }

    def submit_feedback(
        self,
        *,
        user_id: str,
        session_id: str,
        response_id: str,
        helpful: bool,
        category: FeedbackCategory | None = None,
        comment: str | None = None,
        tool_used: str | None = None,
        latency_seconds: float | None = None,
        model_name: str | None = None,
        prompt_version: str | None = None,
        hardware_profile: str | None = None,
    ) -> FeedbackRecord:
        """Create or update a recruiter's feedback idempotently."""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        clean_comment = (comment or "").strip()[:500] or None
        clean_cat = None if helpful else (category or "other")

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                """
                SELECT 1 FROM assistant_feedback
                WHERE user_id = ? AND session_id = ? AND response_id = ?
                """,
                (user_id, session_id, response_id),
            ).fetchone()
            is_update = existing is not None

            conn.execute(
                """
                INSERT INTO assistant_feedback (
                    user_id, session_id, response_id, helpful, category, comment,
                    tool_used, latency_seconds, model_name, prompt_version,
                    hardware_profile, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, session_id, response_id) DO UPDATE SET
                    helpful = excluded.helpful,
                    category = excluded.category,
                    comment = excluded.comment,
                    tool_used = excluded.tool_used,
                    latency_seconds = excluded.latency_seconds,
                    model_name = excluded.model_name,
                    prompt_version = excluded.prompt_version,
                    hardware_profile = excluded.hardware_profile,
                    updated_at = excluded.updated_at
                """,
                (
                    user_id,
                    session_id,
                    response_id,
                    1 if helpful else 0,
                    clean_cat,
                    clean_comment,
                    tool_used,
                    latency_seconds,
                    model_name,
                    prompt_version,
                    hardware_profile,
                    now,
                ),
            )
            conn.commit()

        return FeedbackRecord(
            response_id=response_id,
            session_id=session_id,
            user_id=user_id,
            helpful=helpful,
            category=clean_cat,  # type: ignore[arg-type]
            comment=clean_comment,
            tool_used=tool_used,
            latency_seconds=latency_seconds,
            model_name=model_name,
            prompt_version=prompt_version,
            hardware_profile=hardware_profile,
            updated_at=now,
            is_update=is_update,
        )

    def get_summary(self, *, user_id: str | None = None) -> FeedbackSummary:
        """Compute anonymized aggregate metrics (optionally scoped to one user)."""
        with self._lock, self._connect() as conn:
            if user_id is not None:
                rows = conn.execute(
                    "SELECT helpful, category, tool_used, latency_seconds FROM assistant_feedback WHERE user_id = ?",
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT helpful, category, tool_used, latency_seconds FROM assistant_feedback"
                ).fetchall()

        total = len(rows)
        if total == 0:
            return FeedbackSummary(
                total_count=0,
                positive_count=0,
                negative_count=0,
                satisfaction_rate=None,
                mean_latency_seconds=None,
                by_category={},
                by_tool={},
            )

        positive = sum(1 for r in rows if int(r["helpful"]) == 1)
        negative = total - positive
        latencies = [float(r["latency_seconds"]) for r in rows if r["latency_seconds"] is not None]
        by_category: dict[str, int] = {}
        by_tool: dict[str, int] = {}
        for r in rows:
            if r["category"]:
                k = str(r["category"])
                by_category[k] = by_category.get(k, 0) + 1
            if r["tool_used"]:
                t = str(r["tool_used"])
                by_tool[t] = by_tool.get(t, 0) + 1

        return FeedbackSummary(
            total_count=total,
            positive_count=positive,
            negative_count=negative,
            satisfaction_rate=round(positive / total, 4),
            mean_latency_seconds=round(sum(latencies) / len(latencies), 3) if latencies else None,
            by_category=by_category,
            by_tool=by_tool,
        )

    def delete_feedback(self, *, user_id: str, session_id: str, response_id: str) -> bool:
        """Delete a feedback owned by `user_id`."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                DELETE FROM assistant_feedback
                WHERE user_id = ? AND session_id = ? AND response_id = ?
                """,
                (user_id, session_id, response_id),
            )
            conn.commit()
            return cur.rowcount > 0
