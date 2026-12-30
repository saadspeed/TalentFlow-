"""Business tool adapters for TalentFlow AI Assistant."""

from src.assistant.adapters.base import ToolAdapter, UnavailableToolAdapter
from src.assistant.adapters.http_adapter import (
    CallableToolAdapter,
    HttpToolAdapter,
    build_teammate_http_adapters,
)
from src.assistant.adapters.postgres_adapter import (
    PostgresGetJobAdapter,
    PostgresListJobsAdapter,
)
from src.assistant.adapters.registry import AdapterRegistry, create_default_registry

__all__ = [
    "AdapterRegistry",
    "CallableToolAdapter",
    "HttpToolAdapter",
    "PostgresGetJobAdapter",
    "PostgresListJobsAdapter",
    "ToolAdapter",
    "UnavailableToolAdapter",
    "build_teammate_http_adapters",
    "create_default_registry",
]
