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
) -> AdapterRegistry:
    """Build the default Phase 4 registry: PostgreSQL for jobs, unavailable for undelivered modules."""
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
    for name, contract in TOOL_REGISTRY.items():
        if name not in {"get_job", "list_jobs"}:
            registry.register(
                UnavailableToolAdapter(
                    tool_name=name,
                    module_label=contract.module,
                )
            )
    return registry
