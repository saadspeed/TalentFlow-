"""Injectable adapter registry for all 8 TalentFlow AI assistant tools."""

from __future__ import annotations

from typing import Any, Callable

from src.assistant.adapters.base import ToolAdapter, UnavailableToolAdapter
from src.assistant.adapters.postgres_adapter import (
    PostgresGetJobAdapter,
    PostgresListJobsAdapter,
)
from src.assistant.tool_contracts import TOOL_REGISTRY, ToolResult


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


def create_default_registry(
    connection_factory: Callable[[], Any] | None = None,
    database_url: str | None = None,
    internal_api_url: str | None = None,
    enabled_http_tools: set[str] | None = None,
) -> AdapterRegistry:
    """Build the default registry: PostgreSQL for jobs, optional HTTP adapters for delivered modules."""
    import os

    from src.assistant.adapters.http_adapter import build_teammate_http_adapters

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

    api_url = (internal_api_url or os.getenv("TALENTFLOW_INTERNAL_API_URL", "")).strip()
    if enabled_http_tools is None:
        raw_tools = os.getenv("TALENTFLOW_ENABLED_HTTP_TOOLS", "").strip()
        enabled_http_tools = {t.strip() for t in raw_tools.split(",") if t.strip()}

    http_adapters = build_teammate_http_adapters(api_url) if api_url else {}
    for name, contract in TOOL_REGISTRY.items():
        if name in {"get_job", "list_jobs"}:
            continue
        if name in http_adapters and (not enabled_http_tools or name in enabled_http_tools):
            registry.register(http_adapters[name])
        else:
            registry.register(
                UnavailableToolAdapter(
                    tool_name=name,
                    module_label=contract.module,
                )
            )
    return registry
