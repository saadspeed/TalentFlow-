"""Injectable adapter registry for all 8 TalentFlow AI assistant tools.

Automatically connects PostgreSQL adapters (`get_job`, `list_jobs`) and probes
the configured internal FastAPI service (`TALENTFLOW_INTERNAL_API_URL`) via
`/openapi.json` to connect ONLY the teammate HTTP adapters whose routes are
actually live and authorized. Never marks an unreachable or unmounted tool as
`connected`.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable
from urllib.parse import urlparse

from dotenv import load_dotenv
import httpx

from src.assistant.adapters.base import ToolAdapter, UnavailableToolAdapter
from src.assistant.adapters.postgres_adapter import (
    PostgresGetJobAdapter,
    PostgresListJobsAdapter,
)
from src.assistant.adapters.rag_adapter import HRDocumentRAGAdapter
from src.assistant.tool_contracts import TOOL_REGISTRY, ToolResult

logger = logging.getLogger(__name__)

# Canonical mapping between C5 HTTP tools and their live FastAPI OpenAPI routes.
HTTP_TOOL_OPENAPI_ROUTES: dict[str, tuple[str, str]] = {
    "search_candidates": ("post", "/api/search"),
    "analyze_cv": ("get", "/api/candidates/{candidate_id}/analysis"),
    "match_candidate": ("post", "/api/matching"),
    "recommend_candidates": ("get", "/api/recommendations/{job_id}"),
    "generate_interview": ("post", "/api/interviews/generate"),
    "get_recruitment_status": ("get", "/api/tracking"),
}


def _is_valid_http_url(url: str) -> bool:
    """Return True iff *url* is a well-formed http:// or https:// base URL."""
    cleaned = (url or "").strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return False
    parsed = urlparse(cleaned)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def probe_available_http_tools(
    api_url: str,
    timeout: float = 2.0,
    http_client: Any | None = None,
) -> set[str]:
    """Probe `{api_url}/openapi.json` and return only tools whose routes are live.

    Returns an empty set if the URL is invalid, the server is unreachable, the
    probe times out, or the response is not a valid OpenAPI JSON document.
    """
    if not _is_valid_http_url(api_url):
        logger.warning("Invalid TALENTFLOW_INTERNAL_API_URL ignored: %r", api_url)
        return set()

    openapi_url = f"{api_url.rstrip('/')}/openapi.json"
    try:
        requester = http_client.request if http_client is not None else httpx.request
        resp = requester("GET", openapi_url, timeout=timeout)
    except (httpx.TimeoutException, TimeoutError):
        logger.warning("HTTP probe timed out for %s", openapi_url)
        return set()
    except Exception as exc:
        logger.warning("HTTP probe failed for %s (%s)", openapi_url, type(exc).__name__)
        return set()

    if getattr(resp, "status_code", None) != 200:
        logger.warning(
            "HTTP probe returned status %s for %s",
            getattr(resp, "status_code", None),
            openapi_url,
        )
        return set()

    try:
        payload = resp.json()
    except Exception:
        logger.warning("HTTP probe received invalid JSON from %s", openapi_url)
        return set()

    if not isinstance(payload, dict) or not isinstance(payload.get("paths"), dict):
        logger.warning("HTTP probe received malformed OpenAPI schema from %s", openapi_url)
        return set()

    paths = payload["paths"]
    available: set[str] = set()
    for tool_name, (method, route_path) in HTTP_TOOL_OPENAPI_ROUTES.items():
        route_spec = paths.get(route_path)
        if isinstance(route_spec, dict) and method in {k.lower() for k in route_spec.keys()}:
            available.add(tool_name)
    return available


class AdapterRegistry:
    """Central registry mapping canonical tool names to executable adapters."""

    def __init__(self, adapters: dict[str, ToolAdapter] | None = None) -> None:
        self._adapters: dict[str, ToolAdapter] = {}
        if adapters:
            for adapter in adapters.values():
                self.register(adapter)

    def register(self, adapter: ToolAdapter) -> None:
        if adapter.tool_name not in TOOL_REGISTRY:
            raise ValueError(f"Cannot register unknown tool: {adapter.tool_name}")
        self._adapters[adapter.tool_name] = adapter

    def get(self, tool_name: str) -> ToolAdapter:
        if tool_name not in TOOL_REGISTRY:
            raise ValueError(f"Unknown tool: {tool_name}")
        if tool_name in self._adapters:
            return self._adapters[tool_name]
        contract = TOOL_REGISTRY[tool_name]
        return UnavailableToolAdapter(
            tool_name=tool_name,
            module_label=contract.module,
        )

    def execute(self, tool_name: str, validated_arguments: dict[str, Any]) -> ToolResult:
        adapter = self.get(tool_name)
        return adapter.execute(validated_arguments)

    def list_statuses(self) -> dict[str, str]:
        """Return whether each canonical tool has a live adapter or is unavailable."""
        statuses: dict[str, str] = {}
        for name in TOOL_REGISTRY:
            adapter = self.get(name)
            statuses[name] = (
                "unavailable"
                if isinstance(adapter, UnavailableToolAdapter)
                else "connected"
            )
        return statuses


def _parse_enabled_http_tools(raw_value: str | None) -> set[str]:
    """Parse and whitelist comma-separated HTTP tool names from configuration."""
    if not raw_value:
        return set()
    parsed: set[str] = set()
    for token in raw_value.split(","):
        name = token.strip()
        if not name:
            continue
        if name not in HTTP_TOOL_OPENAPI_ROUTES:
            logger.warning("Ignoring unknown tool in TALENTFLOW_ENABLED_HTTP_TOOLS: %r", name)
            continue
        parsed.add(name)
    return parsed


def create_default_registry(
    connection_factory: Callable[[], Any] | None = None,
    database_url: str | None = None,
    internal_api_url: str | None = None,
    enabled_http_tools: set[str] | None = None,
    http_timeout: float | None = None,
    probe_timeout: float | None = None,
    http_client: Any | None = None,
    verify_service: bool = True,
) -> AdapterRegistry:
    """Build the default registry: PostgreSQL for jobs, verified HTTP adapters for live modules."""
    from src.assistant.adapters.http_adapter import build_teammate_http_adapters

    load_dotenv()

    registry = AdapterRegistry()
    registry.register(
        PostgresGetJobAdapter(
            connection_factory=connection_factory,
            database_url=database_url,
        )
    )
    registry.register(
        PostgresListJobsAdapter(
            connection_factory=connection_factory,
            database_url=database_url,
        )
    )

    api_url = (
        internal_api_url
        if internal_api_url is not None
        else os.getenv("TALENTFLOW_INTERNAL_API_URL", "")
    ).strip()

    if enabled_http_tools is None:
        allowed_tools = _parse_enabled_http_tools(os.getenv("TALENTFLOW_ENABLED_HTTP_TOOLS", ""))
    else:
        allowed_tools = {t for t in enabled_http_tools if t in HTTP_TOOL_OPENAPI_ROUTES}

    effective_http_timeout = (
        http_timeout
        if http_timeout is not None
        else float(os.getenv("TALENTFLOW_HTTP_TIMEOUT", "30.0") or 30.0)
    )
    effective_probe_timeout = (
        probe_timeout
        if probe_timeout is not None
        else float(os.getenv("TALENTFLOW_HTTP_PROBE_TIMEOUT", "2.0") or 2.0)
    )

    http_adapters: dict[str, ToolAdapter] = {}
    if api_url and _is_valid_http_url(api_url):
        live_tools = (
            probe_available_http_tools(
                api_url=api_url,
                timeout=effective_probe_timeout,
                http_client=http_client,
            )
            if verify_service
            else set(HTTP_TOOL_OPENAPI_ROUTES.keys())
        )
        if live_tools:
            built = build_teammate_http_adapters(
                base_url=api_url,
                timeout=effective_http_timeout,
                http_client=http_client,
            )
            for tool_name in live_tools:
                if not allowed_tools or tool_name in allowed_tools:
                    http_adapters[tool_name] = built[tool_name]
    elif api_url:
        logger.warning("Invalid internal API URL configured; HTTP adapters disabled.")

    for name, contract in TOOL_REGISTRY.items():
        if name in {"get_job", "list_jobs"}:
            continue
        if name == "search_hr_documents":
            registry.register(HRDocumentRAGAdapter())
            continue
        if name in http_adapters:
            registry.register(http_adapters[name])
        else:
            registry.register(
                UnavailableToolAdapter(
                    tool_name=name,
                    module_label=contract.module,
                )
            )
    return registry
