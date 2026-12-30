"""Business tool adapters for TalentFlow AI Assistant."""

from src.assistant.adapters.base import ToolAdapter, UnavailableToolAdapter
from src.assistant.adapters.postgres_adapter import (
    PostgresGetJobAdapter,
    PostgresListJobsAdapter,
)
from src.assistant.adapters.registry import AdapterRegistry, create_default_registry

__all__ = [
    "AdapterRegistry",
    "PostgresGetJobAdapter",
    "PostgresListJobsAdapter",
    "ToolAdapter",
    "UnavailableToolAdapter",
    "create_default_registry",
]
