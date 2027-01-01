"""Base interfaces for TalentFlow AI assistant business tool adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.assistant.tool_contracts import ToolResult


class ToolAdapter(ABC):
    """Abstract read-only adapter executing one validated assistant tool."""

    tool_name: str

    @abstractmethod
    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Execute the tool with already-validated arguments."""


class UnavailableToolAdapter(ToolAdapter):
    """Explicit adapter for teammate modules not yet delivered or connected.

    Never fabricates fake scores, analyses, recommendations, or statuses.
    """

    def __init__(self, tool_name: str, module_label: str) -> None:
        self.tool_name = tool_name
        self.module_label = module_label

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(
            tool_name=self.tool_name,
            status="unavailable",
            data=None,
            message=(
                f"Le service métier associé à '{self.tool_name}' ({self.module_label}) "
                "n'est pas encore connecté. Aucun résultat n'a été généré."
            ),
            error_code="MODULE_UNAVAILABLE",
            sources=[],
        )
