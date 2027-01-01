"""Read-only parameterized PostgreSQL adapters for Module 1 job offers."""

from __future__ import annotations

import os
from typing import Any, Callable

from dotenv import load_dotenv
import psycopg
from psycopg.rows import dict_row

from src.assistant.adapters.base import ToolAdapter
from src.assistant.tool_contracts import ToolResult

load_dotenv()

MAX_DESCRIPTION_CHARS = 900
DEFAULT_LIST_JOBS_LIMIT = 10


def default_postgres_connection(database_url: str | None = None):
    """Open a read-only-intended psycopg connection using DATABASE_URL with timeouts."""
    url = database_url or os.getenv("DATABASE_URL")
    if not url or not url.strip():
        raise ValueError("DATABASE_URL environment variable is not configured.")
    return psycopg.connect(
        url,
        row_factory=dict_row,
        connect_timeout=5,
        options="-c statement_timeout=5000",
    )


class PostgresGetJobAdapter(ToolAdapter):
    """Retrieve a single job offer from PostgreSQL (`job_offers` table)."""

    tool_name = "get_job"

    def __init__(
        self,
        connection_factory: Callable[[], Any] | None = None,
        database_url: str | None = None,
    ) -> None:
        self._database_url = database_url
        self._connection_factory = connection_factory or (
            lambda: default_postgres_connection(self._database_url)
        )

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        job_id = arguments["job_id"]
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT job_id, job_title, company_name, job_description, description_length
                        FROM job_offers
                        WHERE job_id = %s
                        """,
                        (job_id,),
                    )
                    row = cur.fetchone()
        except ValueError as exc:
            return ToolResult(
                tool_name=self.tool_name,
                status="unavailable",
                message=str(exc),
                error_code="DATABASE_NOT_CONFIGURED",
            )
        except (psycopg.Error, OSError) as exc:
            return ToolResult(
                tool_name=self.tool_name,
                status="unavailable",
                message=f"Base de données PostgreSQL indisponible ({type(exc).__name__}).",
                error_code="DATABASE_UNAVAILABLE",
            )

        if not row:
            return ToolResult(
                tool_name=self.tool_name,
                status="not_found",
                message=f"Aucune offre trouvée pour l'identifiant '{job_id}'.",
                error_code="JOB_NOT_FOUND",
            )

        desc = str(row.get("job_description") or "")
        truncated = len(desc) > MAX_DESCRIPTION_CHARS
        if truncated:
            desc = desc[: MAX_DESCRIPTION_CHARS - 3] + "..."

        return ToolResult(
            tool_name=self.tool_name,
            status="ok",
            data={
                "job_id": row["job_id"],
                "job_title": row["job_title"],
                "company_name": row["company_name"],
                "job_description": desc,
                "description_length": row.get("description_length"),
                "description_truncated": truncated,
            },
            message=f"Offre {row['job_id']} récupérée avec succès.",
            sources=[{"type": "job", "id": str(row["job_id"])}],
        )


class PostgresListJobsAdapter(ToolAdapter):
    """List available job offers from PostgreSQL (`job_offers` table)."""

    tool_name = "list_jobs"

    def __init__(
        self,
        connection_factory: Callable[[], Any] | None = None,
        database_url: str | None = None,
        limit: int = DEFAULT_LIST_JOBS_LIMIT,
    ) -> None:
        self._database_url = database_url
        self._connection_factory = connection_factory or (
            lambda: default_postgres_connection(self._database_url)
        )
        self._limit = max(1, min(limit, 25))

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            with self._connection_factory() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) AS total FROM job_offers")
                    total_row = cur.fetchone()
                    total = int(total_row["total"]) if total_row else 0

                    cur.execute(
                        """
                        SELECT job_id, job_title, company_name
                        FROM job_offers
                        ORDER BY job_id
                        LIMIT %s
                        """,
                        (self._limit,),
                    )
                    rows = cur.fetchall()
        except ValueError as exc:
            return ToolResult(
                tool_name=self.tool_name,
                status="unavailable",
                message=str(exc),
                error_code="DATABASE_NOT_CONFIGURED",
            )
        except (psycopg.Error, OSError) as exc:
            return ToolResult(
                tool_name=self.tool_name,
                status="unavailable",
                message=f"Base de données PostgreSQL indisponible ({type(exc).__name__}).",
                error_code="DATABASE_UNAVAILABLE",
            )

        jobs = [
            {
                "job_id": r["job_id"],
                "job_title": r["job_title"],
                "company_name": r["company_name"],
            }
            for r in rows
        ]
        sources = [{"type": "job", "id": str(j["job_id"])} for j in jobs]

        return ToolResult(
            tool_name=self.tool_name,
            status="ok",
            data={
                "total": total,
                "returned": len(jobs),
                "jobs": jobs,
            },
            message=f"{len(jobs)} offre(s) retournée(s) sur {total} disponible(s).",
            sources=sources,
        )
