"""Structured conversational memory & ordinal reference resolution (C5 — Phase 5).

Guarantees:
- Stores ONLY lightweight entity IDs, ordering, and query metadata (never raw CVs
  or full attached documents).
- Resolves ordinal references ("le premier", "the second", "les deux précédents",
  "la même offre", "reprends notre dernière recherche") deterministically.
- Requests clarification whenever a reference is ambiguous or out of range —
  never silently guesses a business ID.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


_FIRST_RE = re.compile(r"\b(premier\w*|premi[èe]re\w*|1er|1[èe]re|first)\b", re.IGNORECASE)
_SECOND_RE = re.compile(r"\b(deuxi[èe]me|second\w*|2e|2[èe]me|second)\b", re.IGNORECASE)
_THIRD_RE = re.compile(r"\b(troisi[èe]me|3e|3[èe]me|third)\b", re.IGNORECASE)
_BOTH_PREV_RE = re.compile(r"\b(deux\s+pr[ée]c[ée]dents?|both\s+previous|les\s+deux)\b", re.IGNORECASE)
_SAME_JOB_RE = re.compile(r"\b(m[êe]me\s+offre|m[êe]me\s+poste|same\s+job|same\s+offer)\b", re.IGNORECASE)
_RESUME_SEARCH_RE = re.compile(
    r"\b(reprends?\s+(notre\s+)?derni[èe]re\s+recherche|resume\s+(our\s+)?last\s+search)\b",
    re.IGNORECASE,
)


class ConversationMemoryContext(BaseModel):
    """Lightweight structured memory state per isolated user session."""

    model_config = ConfigDict(extra="forbid")

    recent_candidate_ids: list[str] = Field(default_factory=list, max_length=20)
    recent_job_ids: list[str] = Field(default_factory=list, max_length=20)
    selected_candidate_id: str | None = None
    active_job_id: str | None = None
    last_search_query: str | None = None
    pending_workflow_step: str | None = None

    def record_candidates(self, candidate_ids: list[str]) -> None:
        cleaned = [c for c in candidate_ids if c]
        if cleaned:
            self.recent_candidate_ids = list(dict.fromkeys(cleaned))[:20]

    def record_jobs(self, job_ids: list[str]) -> None:
        cleaned = [j for j in job_ids if j]
        if cleaned:
            self.recent_job_ids = list(dict.fromkeys(cleaned))[:20]
            self.active_job_id = cleaned[0]


class ReferenceResolution(BaseModel):
    """Outcome of deterministic ordinal/anaphoric resolution."""

    model_config = ConfigDict(extra="forbid")

    candidate_ids: list[str] = Field(default_factory=list)
    job_id: str | None = None
    search_query: str | None = None
    needs_clarification: bool = False
    clarification_message: str | None = None


def resolve_ordinal_reference(
    user_message: str,
    memory: ConversationMemoryContext,
) -> ReferenceResolution:
    """Resolve ordinal or contextual references against structured session memory."""
    text = (user_message or "").strip()
    cands = memory.recent_candidate_ids
    res = ReferenceResolution()

    if _BOTH_PREV_RE.search(text):
        if len(cands) >= 2:
            res.candidate_ids = cands[:2]
        else:
            res.needs_clarification = True
            res.clarification_message = (
                "Il n'y a pas assez de candidats récents en mémoire pour comparer les deux précédents. "
                "Veuillez préciser les identifiants `cand_XXXXX` souhaités."
            )
    elif _FIRST_RE.search(text):
        if len(cands) >= 1:
            res.candidate_ids = [cands[0]]
        else:
            res.needs_clarification = True
            res.clarification_message = "Aucun candidat récent en mémoire. Veuillez lancer une recherche ou préciser un `cand_XXXXX`."
    elif _SECOND_RE.search(text):
        if len(cands) >= 2:
            res.candidate_ids = [cands[1]]
        else:
            res.needs_clarification = True
            res.clarification_message = "Le deuxième candidat n'est pas disponible dans la dernière liste."
    elif _THIRD_RE.search(text):
        if len(cands) >= 3:
            res.candidate_ids = [cands[2]]
        else:
            res.needs_clarification = True
            res.clarification_message = "Le troisième candidat n'est pas disponible dans la dernière liste."

    if _SAME_JOB_RE.search(text):
        if memory.active_job_id:
            res.job_id = memory.active_job_id
        elif memory.recent_job_ids:
            res.job_id = memory.recent_job_ids[0]
        else:
            res.needs_clarification = True
            res.clarification_message = "Aucune offre active en mémoire. Veuillez indiquer un identifiant `job_XXXXX`."

    if _RESUME_SEARCH_RE.search(text):
        if memory.last_search_query:
            res.search_query = memory.last_search_query
        else:
            res.needs_clarification = True
            res.clarification_message = "Aucune recherche précédente à reprendre dans cette session."

    return res


def compact_history_for_budget(
    messages: list[dict[str, Any]],
    *,
    keep_recent: int = 6,
    max_total_chars: int = 2400,
) -> tuple[list[dict[str, str]], list[str]]:
    """Keep recent turns verbatim and preserve exact IDs mentioned in older turns."""
    normalized = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in messages
        if isinstance(m, dict) and str(m.get("content", "")).strip()
    ]
    id_re = re.compile(r"\b(?:cand|job)_[0-9]{5}\b")
    if len(normalized) <= keep_recent:
        ids = sorted({m for msg in normalized for m in id_re.findall(msg["content"])})
        return normalized, ids

    older = normalized[:-keep_recent]
    recent = normalized[-keep_recent:]
    preserved_ids = sorted({m for msg in older for m in id_re.findall(msg["content"])})

    total = sum(len(m["content"]) for m in recent)
    while len(recent) > 1 and total > max_total_chars:
        dropped = recent.pop(0)
        preserved_ids = sorted(set(preserved_ids) | set(id_re.findall(dropped["content"])))
        total -= len(dropped["content"])

    return recent, preserved_ids
