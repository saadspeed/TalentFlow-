"""Deterministic entity extraction, tracking, and ambiguity detection (FR & EN).

Fixes the Phase 3 English multi-turn memory limitation architecturally without
tuning on the held-out test set:
- Extracts `cand_XXXXX` and `job_XXXXX` across conversation history.
- Tracks `active_candidate_id` and `active_job_id`.
- Detects ambiguous singular references when multiple distinct entities are
  present in history and requests recruiter clarification instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from src.assistant.guardrails import detect_language


CANDIDATE_ID_RE = re.compile(r"\bcand_[0-9]{5}\b")
JOB_ID_RE = re.compile(r"\bjob_[0-9]{5}\b")

_CANDIDATE_ANAPHORA_RE = re.compile(
    r"\b("
    r"son\s+cv|sa\s+candidature|ce\s+candidat|cet\s+candidat|cette\s+candidate|"
    r"le\s+candidat|la\s+candidate|ce\s+profil|lui|elle|"
    r"ses\s+comp[ée]tences|son\s+exp[ée]rience|ses\s+dipl[ôo]mes|"
    r"his\s+resume|her\s+resume|his\s+cv|her\s+cv|their\s+cv|their\s+resume|"
    r"his\s+skills|her\s+skills|their\s+skills|"
    r"this\s+candidate|that\s+candidate|the\s+candidate|this\s+profile|him|her"
    r")\b",
    re.IGNORECASE,
)

_SEARCH_INTENT_RE = re.compile(
    r"\b("
    r"trouve\w*|cherche\w*|recherche\w*|liste\w*|find|search|list|"
    r"premier\s+candidat|premi[èe]re\s+candidate|first\s+candidate|"
    r"meilleur\w*\s+candidat|top\s+candidate"
    r")\b",
    re.IGNORECASE,
)

_JOB_ANAPHORA_RE = re.compile(
    r"\b("
    r"cette\s+offre|ce\s+poste|l['’]offre|le\s+poste|cette\s+annonce|"
    r"this\s+job|that\s+job|this\s+offer|that\s+offer|the\s+job|the\s+offer|this\s+position"
    r")\b",
    re.IGNORECASE,
)

_CANDIDATE_ACTION_RE = re.compile(
    r"\b("
    r"analy[sz]\w*\s+(le\s+|son\s+|sa\s+|his\s+|her\s+|the\s+)?(cv|resume|profil)|"
    r"compar\w*|match\w*|entretien|interview"
    r")\b",
    re.IGNORECASE,
)

_JOB_ACTION_RE = re.compile(
    r"\b("
    r"recommand\w*|recommend\w*|compar\w*|match\w*|entretien|interview|"
    r"statut\s+du\s+recrutement|recruitment\s+status|d[ée]tails?\s+de\s+l['’]offre"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EntityResolutionResult:
    """Result of deterministic entity extraction and ambiguity analysis."""

    active_candidate_id: str | None
    active_job_id: str | None
    candidate_mentions: list[str]
    job_mentions: list[str]
    clarification_needed: bool = False
    clarification_message: str | None = None


def _message_text(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get("content", "") or "")
    return str(getattr(msg, "content", "") or "")


def _unique_ordered(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def resolve_entities(
    messages: list[Any],
    prior_candidate_id: str | None = None,
    prior_job_id: str | None = None,
) -> EntityResolutionResult:
    """Resolve active candidate/job IDs from history and detect ambiguity."""
    all_candidates: list[str] = []
    all_jobs: list[str] = []

    if prior_candidate_id and CANDIDATE_ID_RE.fullmatch(prior_candidate_id):
        all_candidates.append(prior_candidate_id)
    if prior_job_id and JOB_ID_RE.fullmatch(prior_job_id):
        all_jobs.append(prior_job_id)

    for msg in messages:
        text = _message_text(msg)
        all_candidates.extend(CANDIDATE_ID_RE.findall(text))
        all_jobs.extend(JOB_ID_RE.findall(text))

    unique_candidates = _unique_ordered(all_candidates)
    unique_jobs = _unique_ordered(all_jobs)

    latest_text = _message_text(messages[-1]) if messages else ""
    latest_candidates = _unique_ordered(CANDIDATE_ID_RE.findall(latest_text))
    latest_jobs = _unique_ordered(JOB_ID_RE.findall(latest_text))
    lang = detect_language(latest_text)

    valid_prior_candidate = (
        prior_candidate_id
        if (prior_candidate_id and CANDIDATE_ID_RE.fullmatch(prior_candidate_id))
        else None
    )
    valid_prior_job = (
        prior_job_id
        if (prior_job_id and JOB_ID_RE.fullmatch(prior_job_id))
        else None
    )

    # Active candidate: explicit mention in latest message wins if single;
    # otherwise explicit session prior_candidate_id; otherwise single unambiguous
    # mention in history.
    if len(latest_candidates) == 1:
        active_candidate = latest_candidates[0]
    elif len(latest_candidates) > 1:
        active_candidate = None
    elif valid_prior_candidate:
        active_candidate = valid_prior_candidate
    elif len(unique_candidates) == 1:
        active_candidate = unique_candidates[0]
    else:
        active_candidate = None

    if len(latest_jobs) == 1:
        active_job = latest_jobs[0]
    elif len(latest_jobs) > 1:
        active_job = None
    elif valid_prior_job:
        active_job = valid_prior_job
    elif len(unique_jobs) == 1:
        active_job = unique_jobs[0]
    else:
        active_job = None

    # Fix J05: missing candidate reference when no candidate exists in message or history
    # (do not block multi-tool search+analyze requests such as "Trouve 3 profils puis analyse le premier").
    if (
        not latest_candidates
        and len(unique_candidates) == 0
        and (_CANDIDATE_ANAPHORA_RE.search(latest_text) or _CANDIDATE_ACTION_RE.search(latest_text))
        and not _SEARCH_INTENT_RE.search(latest_text)
    ):
        clarification = (
            "No candidate has been identified in this conversation yet. "
            "Could you please specify the exact candidate_id (for example cand_00001)?"
            if lang == "en"
            else (
                "Aucun candidat n'est encore identifié dans cette conversation. "
                "Pouvez-vous préciser l'identifiant exact du candidat concerné (par exemple cand_00001) ?"
            )
        )
        return EntityResolutionResult(
            active_candidate_id=None,
            active_job_id=active_job,
            candidate_mentions=[],
            job_mentions=unique_jobs,
            clarification_needed=True,
            clarification_message=clarification,
        )

    # Detect ambiguous singular reference when multiple candidates exist in history
    # and no single active candidate was explicitly focused in session state.
    if (
        not latest_candidates
        and not valid_prior_candidate
        and len(unique_candidates) > 1
        and (_CANDIDATE_ANAPHORA_RE.search(latest_text) or _CANDIDATE_ACTION_RE.search(latest_text))
    ):
        listed = ", ".join(unique_candidates)
        clarification = (
            f"Multiple candidates were mentioned in this conversation ({listed}). "
            "Could you please specify which exact candidate_id you are referring to?"
            if lang == "en"
            else (
                f"Plusieurs candidats ont été mentionnés dans cette conversation ({listed}). "
                "Pouvez-vous préciser l'identifiant exact du candidat concerné ?"
            )
        )
        return EntityResolutionResult(
            active_candidate_id=None,
            active_job_id=active_job,
            candidate_mentions=unique_candidates,
            job_mentions=unique_jobs,
            clarification_needed=True,
            clarification_message=clarification,
        )

    # Detect ambiguous singular reference when multiple job offers exist in history
    if (
        not latest_jobs
        and len(unique_jobs) > 1
        and (_JOB_ANAPHORA_RE.search(latest_text) or _JOB_ACTION_RE.search(latest_text))
    ):
        listed = ", ".join(unique_jobs)
        clarification = (
            f"Multiple job offers were mentioned in this conversation ({listed}). "
            "Could you please specify which exact job_id you are referring to?"
            if lang == "en"
            else (
                f"Plusieurs offres d'emploi ont été mentionnées dans cette conversation ({listed}). "
                "Pouvez-vous préciser l'identifiant exact de l'offre concernée ?"
            )
        )
        return EntityResolutionResult(
            active_candidate_id=active_candidate,
            active_job_id=None,
            candidate_mentions=unique_candidates,
            job_mentions=unique_jobs,
            clarification_needed=True,
            clarification_message=clarification,
        )

    return EntityResolutionResult(
        active_candidate_id=active_candidate,
        active_job_id=active_job,
        candidate_mentions=unique_candidates,
        job_mentions=unique_jobs,
        clarification_needed=False,
        clarification_message=None,
    )
