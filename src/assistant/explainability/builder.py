"""Deterministic Explainable AI (XAI) cards grounded strictly in real tool outputs.

Guarantees:
- Never invents a score, sub-score, skill, or probability of hiring success.
- Distinguishes search relevance scores from matching/recommendation scores.
- Distinguishes confirmed missing criteria from unavailable/unreported fields.
- Limits explanations strictly to job-relevant professional criteria.
- Always reminds that the final recruitment decision belongs to the human recruiter.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


ScoreType = Literal[
    "search_relevance",
    "matching_score",
    "recommendation_score",
    "cv_profile_facts",
    "document_retrieval",
]

_HUMAN_DECISION_LIMIT = (
    "Aide à la décision basée uniquement sur les données disponibles. "
    "Un score métier n'est pas une probabilité de réussite ; "
    "la décision finale appartient toujours au recruteur humain."
)


class ScoreCriterion(BaseModel):
    """One verified numeric sub-score returned directly by a business module."""

    model_config = ConfigDict(extra="forbid")

    label: str
    value: float
    scale_max: float = 1.0


class ExplainabilityCard(BaseModel):
    """Structured explanation card attached to an assistant response."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    source_tool: str
    score_type: ScoreType
    score_value: float | None = None
    score_scale: str | None = None
    criteria: list[ScoreCriterion] = Field(default_factory=list)
    verified_strengths: list[str] = Field(default_factory=list)
    confirmed_missing: list[str] = Field(default_factory=list)
    unavailable_fields: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    limitations: str = _HUMAN_DECISION_LIMIT


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return round(float(val), 4)
    except (TypeError, ValueError):
        return None


def _clean_str_list(val: Any, limit: int = 12) -> list[str]:
    if not isinstance(val, list):
        return []
    out: list[str] = []
    for item in val:
        s = str(item).strip() if item is not None else ""
        if s and s not in out:
            out.append(s)
        if len(out) >= limit:
            break
    return out


def _cards_from_search(data: dict[str, Any]) -> list[ExplainabilityCard]:
    rows = data.get("results") if isinstance(data.get("results"), list) else []
    cards: list[ExplainabilityCard] = []
    for item in rows[:5]:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("candidate_id") or "").strip()
        if not cid:
            continue
        score = _to_float(item.get("relevance_score", item.get("score")))
        matched = _clean_str_list(item.get("matched_skills"))
        unavailable: list[str] = []
        if score is None:
            unavailable.append("relevance_score")
        if not matched:
            unavailable.append("matched_skills")
        cards.append(
            ExplainabilityCard(
                entity_id=cid,
                source_tool="search_candidates",
                score_type="search_relevance",
                score_value=score,
                score_scale="0-1" if score is not None and score <= 1.0 else ("0-100" if score is not None else None),
                verified_strengths=matched,
                confirmed_missing=[],
                unavailable_fields=unavailable,
                sources=[f"candidate:{cid}"],
                limitations=f"Score de pertinence hybride (recherche), distinct d'un score de matching. {_HUMAN_DECISION_LIMIT}",
            )
        )
    return cards


def _cards_from_match(data: dict[str, Any]) -> list[ExplainabilityCard]:
    cid = str(data.get("candidate_id") or "").strip()
    jid = str(data.get("job_id") or "").strip()
    if not cid:
        return []

    raw_score = _to_float(data.get("overall_score", data.get("score", data.get("matching_score"))))
    scale_max = 100.0 if (raw_score is not None and raw_score > 1.0) else 1.0
    score_scale = "0-100" if scale_max == 100.0 else ("0-1" if raw_score is not None else None)

    criteria: list[ScoreCriterion] = []
    breakdown = data.get("score_breakdown") if isinstance(data.get("score_breakdown"), dict) else {}
    for key, label in (
        ("semantic_score", "Sémantique"),
        ("skills_score", "Compétences"),
        ("experience_score", "Expérience"),
        ("mandatory_score", "Exigences obligatoires"),
    ):
        sub_val = _to_float(breakdown.get(key, data.get(key)))
        if sub_val is not None:
            sub_max = 100.0 if sub_val > 1.0 else 1.0
            criteria.append(ScoreCriterion(label=label, value=sub_val, scale_max=sub_max))

    matched = _clean_str_list(data.get("matched_skills"))
    missing = _clean_str_list(data.get("missing_skills"))
    unknown = _clean_str_list(data.get("unknown_skills") or data.get("unverified_skills"))
    unavailable = [f"à vérifier: {u}" for u in unknown]
    if raw_score is None:
        unavailable.append("score_global")
    if not criteria:
        unavailable.append("sous_scores_detailles")

    sources = [f"candidate:{cid}"]
    if jid:
        sources.append(f"job:{jid}")

    return [
        ExplainabilityCard(
            entity_id=f"{cid} × {jid}" if jid else cid,
            source_tool="match_candidate",
            score_type="matching_score",
            score_value=raw_score,
            score_scale=score_scale,
            criteria=criteria,
            verified_strengths=matched,
            confirmed_missing=missing,
            unavailable_fields=unavailable,
            sources=sources,
        )
    ]


def _cards_from_recommendations(data: dict[str, Any]) -> list[ExplainabilityCard]:
    rows = data.get("recommendations") or data.get("candidates") or data.get("results")
    if not isinstance(rows, list):
        return []
    jid = str(data.get("job_id") or "").strip()
    cards: list[ExplainabilityCard] = []
    for item in rows[:5]:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("candidate_id") or "").strip()
        if not cid:
            continue
        raw_score = _to_float(item.get("score", item.get("matching_score", item.get("overall_score"))))
        matched = _clean_str_list(item.get("matched_skills"))
        missing = _clean_str_list(item.get("missing_skills"))
        unavailable: list[str] = []
        if raw_score is None:
            unavailable.append("score")
        if not matched:
            unavailable.append("matched_skills")
        sources = [f"candidate:{cid}"]
        if jid:
            sources.append(f"job:{jid}")
        cards.append(
            ExplainabilityCard(
                entity_id=cid,
                source_tool="recommend_candidates",
                score_type="recommendation_score",
                score_value=raw_score,
                score_scale="0-100" if (raw_score is not None and raw_score > 1.0) else ("0-1" if raw_score is not None else None),
                verified_strengths=matched,
                confirmed_missing=missing,
                unavailable_fields=unavailable,
                sources=sources,
            )
        )
    return cards


def _cards_from_cv_analysis(data: dict[str, Any]) -> list[ExplainabilityCard]:
    cid = str(data.get("candidate_id") or "").strip()
    if not cid:
        return []
    skills = _clean_str_list(data.get("skills"))
    esco = _clean_str_list(data.get("esco_normalized_skills"))
    unavailable: list[str] = []
    if data.get("experience_years") is None:
        unavailable.append("experience_years")
    if not data.get("education"):
        unavailable.append("education")
    if not esco:
        unavailable.append("esco_normalized_skills")
    return [
        ExplainabilityCard(
            entity_id=cid,
            source_tool="analyze_cv",
            score_type="cv_profile_facts",
            score_value=None,
            score_scale=None,
            verified_strengths=esco or skills,
            confirmed_missing=[],
            unavailable_fields=unavailable,
            sources=[f"candidate:{cid}"],
            limitations=f"Extraction factuelle CV (aucun score attribué). {_HUMAN_DECISION_LIMIT}",
        )
    ]


def build_explainability_cards(tool_results: list[dict[str, Any]] | None) -> list[ExplainabilityCard]:
    """Build deterministic XAI cards strictly from successful real tool outputs."""
    if not tool_results:
        return []
    cards: list[ExplainabilityCard] = []
    for res in tool_results:
        if not isinstance(res, dict):
            continue
        status = str(res.get("status") or "").lower()
        if status not in {"ok", "success"}:
            continue
        tool = str(res.get("tool") or res.get("tool_name") or "").strip()
        data = res.get("data")
        if not isinstance(data, dict):
            continue
        if tool == "search_candidates":
            cards.extend(_cards_from_search(data))
        elif tool == "match_candidate":
            cards.extend(_cards_from_match(data))
        elif tool == "recommend_candidates":
            cards.extend(_cards_from_recommendations(data))
        elif tool == "analyze_cv":
            cards.extend(_cards_from_cv_analysis(data))
        elif tool == "search_hr_documents":
            hits = data.get("results") if isinstance(data.get("results"), list) else []
            for h in hits[:5]:
                if not isinstance(h, dict):
                    continue
                ref = str(h.get("source_ref") or h.get("filename") or "").strip()
                if not ref:
                    continue
                cards.append(
                    ExplainabilityCard(
                        entity_id=ref,
                        source_tool="search_hr_documents",
                        score_type="document_retrieval",
                        score_value=_to_float(h.get("score")),
                        score_scale="BM25",
                        verified_strengths=[f"Document: {h.get('filename', ref)}"],
                        sources=[f"hr_document:{ref}"],
                        limitations=f"Score lexical BM25 de recherche documentaire RH (distinct d'un score candidat). {_HUMAN_DECISION_LIMIT}",
                    )
                )
    return cards
