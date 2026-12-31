"""Tool schemas for TalentFlow AI LLM evaluation.

Delegates to `src.assistant.tool_contracts` as the single source of truth so
benchmark schemas and runtime Pydantic validators can never drift apart.
"""

from src.assistant.tool_contracts import (
    get_tool_names,
    get_tool_schemas,
)

TOOL_SCHEMAS = get_tool_schemas()

__all__ = [
    "TOOL_SCHEMAS",
    "get_tool_names",
    "get_tool_schemas",
]
