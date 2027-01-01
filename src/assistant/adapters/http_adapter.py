"""Injectable Python-callable and HTTP adapters for teammate business modules.

Allows plugging Modules 2, 3, 4, 5, 6, and 8 into `AdapterRegistry` either
directly via Python callables or over HTTP (FastAPI microservices) without
modifying the LangGraph agent. Never fabricates fake business results.
"""

from __future__ import annotations

import os
from typing import Any, Callable

import httpx

from src.assistant.adapters.base import ToolAdapter
from src.assistant.tool_contracts import ToolResult


class CallableToolAdapter(ToolAdapter):
    """Wrap a teammate's Python function into the standardized ToolAdapter contract."""

    def __init__(
        self,
        tool_name: str,
        fn: Callable[[dict[str, Any]], dict[str, Any] | ToolResult],
        source_extractor: Callable[[dict[str, Any]], list[dict[str, str]]] | None = None,
    ) -> None:
        self.tool_name = tool_name
        self._fn = fn
        self._source_extractor = source_extractor

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            raw = self._fn(arguments)
        except PermissionError as exc:
            return ToolResult(
                tool_name=self.tool_name,
                status="unauthorized",
                message=str(exc) or "Accès non autorisé au module métier.",
                error_code="UNAUTHORIZED",
            )
        except ValueError as exc:
            return ToolResult(
                tool_name=self.tool_name,
                status="validation_error",
                message=str(exc),
                error_code="VALIDATION_ERROR",
            )
        except NotImplementedError:
            return ToolResult(
                tool_name=self.tool_name,
                status="unavailable",
                message=f"Le module métier '{self.tool_name}' n'est pas encore implémenté.",
                error_code="MODULE_UNAVAILABLE",
            )
        except Exception as exc:
            return ToolResult(
                tool_name=self.tool_name,
                status="execution_error",
                message=f"Erreur lors de l'exécution de '{self.tool_name}' ({type(exc).__name__}).",
                error_code="EXECUTION_ERROR",
            )

        if isinstance(raw, ToolResult):
            return raw

        sources = self._source_extractor(raw) if self._source_extractor and isinstance(raw, dict) else []
        return ToolResult(
            tool_name=self.tool_name,
            status="success",
            data=raw,
            message=f"Outil '{self.tool_name}' exécuté avec succès.",
            sources=sources,
        )


class HttpToolAdapter(ToolAdapter):
    """Execute a teammate's module over HTTP following `frontend/API_CONTRACTS.md`."""

    def __init__(
        self,
        tool_name: str,
        base_url: str,
        method: str,
        path_builder: Callable[[dict[str, Any]], str],
        body_builder: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        params_builder: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        source_extractor: Callable[[dict[str, Any]], list[dict[str, str]]] | None = None,
        timeout: float = 15.0,
        http_client: Any | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.base_url = base_url.rstrip("/")
        self.method = method.upper()
        self._path_builder = path_builder
        self._body_builder = body_builder
        self._params_builder = params_builder
        self._source_extractor = source_extractor
        self.timeout = timeout
        self._client = http_client

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        url = f"{self.base_url}{self._path_builder(arguments)}"
        body = self._body_builder(arguments) if self._body_builder else None
        params = self._params_builder(arguments) if self._params_builder else None

        try:
            requester = self._client.request if self._client is not None else httpx.request
            resp = requester(
                self.method,
                url,
                json=body,
                params=params,
                timeout=self.timeout,
            )
        except (httpx.TimeoutException, TimeoutError):
            return ToolResult(
                tool_name=self.tool_name,
                status="unavailable",
                message=f"Délai dépassé lors de l'appel au service '{self.tool_name}'.",
                error_code="SERVICE_TIMEOUT",
            )
        except httpx.HTTPError:
            return ToolResult(
                tool_name=self.tool_name,
                status="unavailable",
                message=f"Service distant indisponible pour '{self.tool_name}'.",
                error_code="SERVICE_UNAVAILABLE",
            )

        if resp.status_code in (401, 403):
            return ToolResult(
                tool_name=self.tool_name,
                status="unauthorized",
                message=f"Accès non autorisé au service '{self.tool_name}'.",
                error_code=f"HTTP_{resp.status_code}",
            )
        if resp.status_code == 404:
            detail_text = ""
            try:
                err_payload = resp.json()
                if isinstance(err_payload, dict):
                    detail_text = str(err_payload.get("detail") or "").strip()
            except ValueError:
                detail_text = ""

            # Distinguish a missing business entity (e.g. "Candidate not found")
            # from an unmounted FastAPI route ("Not Found").
            if detail_text and detail_text.lower() != "not found":
                return ToolResult(
                    tool_name=self.tool_name,
                    status="not_found",
                    message=detail_text,
                    error_code="ENTITY_NOT_FOUND",
                )
            return ToolResult(
                tool_name=self.tool_name,
                status="unavailable",
                message=f"Le service '{self.tool_name}' n'est pas encore déployé ou est indisponible (HTTP 404).",
                error_code="HTTP_404",
            )
        if resp.status_code in (405, 501, 503):
            return ToolResult(
                tool_name=self.tool_name,
                status="unavailable",
                message=f"Le service '{self.tool_name}' n'est pas encore déployé ou est indisponible (HTTP {resp.status_code}).",
                error_code=f"HTTP_{resp.status_code}",
            )
        if resp.status_code == 422:
            return ToolResult(
                tool_name=self.tool_name,
                status="validation_error",
                message=f"Arguments rejetés par le service '{self.tool_name}'.",
                error_code="HTTP_422",
            )
        if resp.status_code >= 500:
            return ToolResult(
                tool_name=self.tool_name,
                status="execution_error",
                message=f"Erreur interne du service '{self.tool_name}' (HTTP {resp.status_code}).",
                error_code=f"HTTP_{resp.status_code}",
            )
        if not (200 <= resp.status_code < 300):
            return ToolResult(
                tool_name=self.tool_name,
                status="execution_error",
                message=f"Réponse inattendue du service '{self.tool_name}' (HTTP {resp.status_code}).",
                error_code=f"HTTP_{resp.status_code}",
            )

        try:
            payload = resp.json()
        except ValueError:
            return ToolResult(
                tool_name=self.tool_name,
                status="execution_error",
                message=f"Réponse JSON invalide reçue de '{self.tool_name}'.",
                error_code="INVALID_JSON",
            )

        sources = (
            self._source_extractor(payload)
            if self._source_extractor and isinstance(payload, dict)
            else []
        )
        return ToolResult(
            tool_name=self.tool_name,
            status="success",
            data=payload,
            message=f"Service '{self.tool_name}' exécuté avec succès.",
            sources=sources,
        )


def build_teammate_http_adapters(
    base_url: str,
    timeout: float = 30.0,
    http_client: Any | None = None,
) -> dict[str, HttpToolAdapter]:
    """Build HTTP adapters translating C5 canonical args to `frontend/API_CONTRACTS.md`."""
    return {
        "search_candidates": HttpToolAdapter(
            tool_name="search_candidates",
            base_url=base_url,
            method="POST",
            path_builder=lambda _a: "/api/search",
            body_builder=lambda a: {
                "query": a["query"],
                "category": (a.get("filters") or {}).get("category"),
                "skills": (a.get("filters") or {}).get("skills"),
                "min_years_experience": (a.get("filters") or {}).get("min_years_experience"),
                "education": (a.get("filters") or {}).get("education"),
                "job_title": (a.get("filters") or {}).get("job_title"),
                "limit": a["top_k"],
            },
            source_extractor=lambda d: [
                {"type": "candidate", "id": str(r["candidate_id"])}
                for r in d.get("results", [])
                if isinstance(r, dict) and r.get("candidate_id")
            ],
            timeout=timeout,
            http_client=http_client,
        ),
        "analyze_cv": HttpToolAdapter(
            tool_name="analyze_cv",
            base_url=base_url,
            method="GET",
            path_builder=lambda a: f"/api/candidates/{a['candidate_id']}/analysis",
            source_extractor=lambda d: (
                [{"type": "candidate", "id": str(d["candidate_id"])}]
                if d.get("candidate_id")
                else []
            ),
            timeout=timeout,
            http_client=http_client,
        ),
        "match_candidate": HttpToolAdapter(
            tool_name="match_candidate",
            base_url=base_url,
            method="POST",
            path_builder=lambda _a: "/api/matching",
            body_builder=lambda a: {
                "job_id": a["job_id"],
                "candidate_id": a["candidate_id"],
            },
            source_extractor=lambda d: [
                s
                for s in (
                    {"type": "candidate", "id": str(d.get("candidate_id", ""))},
                    {"type": "job", "id": str(d.get("job_id", ""))},
                )
                if s["id"]
            ],
            timeout=max(timeout, 120.0),
            http_client=http_client,
        ),
        "recommend_candidates": HttpToolAdapter(
            tool_name="recommend_candidates",
            base_url=base_url,
            method="GET",
            path_builder=lambda a: f"/api/recommendations/{a['job_id']}",
            params_builder=lambda a: {"limit": a["top_k"]},
            source_extractor=lambda d: [
                {"type": "candidate", "id": str(r["candidate_id"])}
                for r in d.get("recommendations", [])
                if isinstance(r, dict) and r.get("candidate_id")
            ],
            timeout=max(timeout, 180.0),
            http_client=http_client,
        ),
        "generate_interview": HttpToolAdapter(
            tool_name="generate_interview",
            base_url=base_url,
            method="POST",
            path_builder=lambda _a: "/api/interviews/generate",
            body_builder=lambda a: {
                "job_id": a["job_id"],
                "candidate_id": a["candidate_id"],
                "question_count": min(
                    (5, 10, 15),
                    key=lambda v: abs(v - int(a.get("number_of_questions", 5))),
                ),
                "interview_type": "technical",
                "language": "fr",
            },
            source_extractor=lambda d: [
                s
                for s in (
                    {"type": "interview", "id": str(d.get("interview_id", ""))},
                    {"type": "candidate", "id": str(d.get("candidate_id", ""))},
                    {"type": "job", "id": str(d.get("job_id", ""))},
                )
                if s["id"]
            ],
            timeout=max(timeout, float(os.getenv("TALENTFLOW_INTERVIEW_HTTP_TIMEOUT", "320.0"))),
            http_client=http_client,
        ),
        "get_recruitment_status": HttpToolAdapter(
            tool_name="get_recruitment_status",
            base_url=base_url,
            method="GET",
            path_builder=lambda _a: "/api/tracking",
            params_builder=lambda a: {"job_id": a["job_id"]},
            source_extractor=lambda d: [
                {"type": "application", "id": str(a["application_id"])}
                for a in d.get("applications", [])
                if isinstance(a, dict) and a.get("application_id")
            ],
            timeout=timeout,
            http_client=http_client,
        ),
    }
