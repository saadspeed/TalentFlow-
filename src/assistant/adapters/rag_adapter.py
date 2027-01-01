"""Local read-only adapter for the isolated HR Document RAG tool (`search_hr_documents`)."""

from __future__ import annotations

import contextvars
from typing import Any

from src.assistant.adapters.base import ToolAdapter
from src.assistant.rag import HRDocumentRAGStore
from src.assistant.tool_contracts import ToolResult


# Server-side authenticated user_id injected per request (never supplied by LLM!)
_active_rag_user_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "active_rag_user_id", default="dev_recruiter"
)


def set_active_rag_user_id(user_id: str) -> contextvars.Token[str]:
    return _active_rag_user_id.set((user_id or "dev_recruiter").strip() or "dev_recruiter")


def reset_active_rag_user_id(token: contextvars.Token[str]) -> None:
    _active_rag_user_id.reset(token)


class HRDocumentRAGAdapter(ToolAdapter):
    """Executes authorized lexical retrieval against `HRDocumentRAGStore`."""

    tool_name = "search_hr_documents"

    def __init__(self, store: HRDocumentRAGStore | None = None) -> None:
        self._store = store

    def _get_store(self) -> HRDocumentRAGStore:
        if self._store is None:
            self._store = HRDocumentRAGStore()
        return self._store

    def is_available(self) -> bool:
        return True

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        query = str(arguments.get("query") or "").strip()
        top_k = int(arguments.get("top_k") or 4)
        if len(query) < 2:
            return ToolResult(
                tool_name=self.tool_name,
                status="validation_error",
                message="La requête documentaire doit contenir au moins 2 caractères.",
                error_code="invalid_query",
            )

        user_id = _active_rag_user_id.get()
        hits = self._get_store().search(query=query, user_id=user_id, top_k=top_k)
        return ToolResult(
            tool_name=self.tool_name,
            status="success",
            data={
                "query": query,
                "count": len(hits),
                "results": [h.model_dump() for h in hits],
            },
            sources=[{"type": "hr_document", "id": h.source_ref} for h in hits],
            message=(
                f"{len(hits)} passage(s) pertinent(s) trouvé(s)."
                if hits
                else "Aucun passage correspondant trouvé dans la base documentaire autorisée."
            ),
        )
