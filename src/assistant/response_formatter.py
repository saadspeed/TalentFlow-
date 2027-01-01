"""Deterministic structured response formatter for C5 AI Assistant.

Guarantees that all real candidates returned by Bilal (Module 2 — Search) and
all real CV analysis fields returned by Yassir (Module 3 — CV Analysis) are
faithfully preserved in the final response without relying on Llama 3.1 8B to
reconstruct structured records from memory. Never fabricates missing data.
"""

from __future__ import annotations

from typing import Any


_HUMAN_DECISION_FR = (
    "Rappel : cette synthèse est une aide à la décision objective. "
    "La décision finale de recrutement appartient toujours au recruteur humain."
)
_HUMAN_DECISION_EN = (
    "Note: this summary is an objective decision-support aid. "
    "The final recruitment decision always belongs to the human recruiter."
)


def _fmt_missing(lang: str) -> str:
    return "Not available" if lang == "en" else "Non disponible"


def _fmt_list(values: Any, lang: str) -> str:
    if not isinstance(values, list) or not values:
        return _fmt_missing(lang)
    cleaned = [str(v).strip() for v in values if v is not None and str(v).strip()]
    return ", ".join(cleaned) if cleaned else _fmt_missing(lang)


def _fmt_score(item: dict[str, Any], lang: str) -> str:
    raw = item.get("relevance_score")
    if raw is None:
        raw = item.get("score")
    if raw is None:
        return _fmt_missing(lang)
    try:
        return f"{float(raw):.4f}"
    except (TypeError, ValueError):
        return str(raw)


def _fmt_experience(value: Any, lang: str) -> str:
    if value is None:
        return _fmt_missing(lang)
    try:
        years = float(value)
        if years.is_integer():
            years_str = str(int(years))
        else:
            years_str = f"{years:.1f}"
        return f"{years_str} years" if lang == "en" else f"{years_str} ans"
    except (TypeError, ValueError):
        return str(value)


def _format_search_section(search_result: dict[str, Any], lang: str) -> str:
    header = "### Search Results" if lang == "en" else "### Résultats de recherche"
    status = search_result.get("status")
    if status not in {"ok", "success"}:
        msg = search_result.get("message") or _fmt_missing(lang)
        return f"{header}\n\n{msg}"

    data = search_result.get("data")
    rows = data.get("results") if isinstance(data, dict) and isinstance(data.get("results"), list) else []
    if not rows:
        empty_msg = (
            "No matching candidates were found for this search."
            if lang == "en"
            else "Aucun candidat correspondant n'a été trouvé pour cette recherche."
        )
        return f"{header}\n\n{empty_msg}"

    lines = [header, ""]
    for idx, item in enumerate(rows, start=1):
        if not isinstance(item, dict):
            continue
        cid = str(item.get("candidate_id") or "").strip() or _fmt_missing(lang)
        category = str(item.get("category") or "").strip() or _fmt_missing(lang)
        score = _fmt_score(item, lang)
        matched_skills = item.get("matched_skills")
        explanation = str(item.get("explanation") or "").strip()

        if lang == "en":
            lines.append(f"{idx}. **{cid}**")
            lines.append(f"   - Category: {category}")
            lines.append(f"   - Relevance score: {score}")
            if isinstance(matched_skills, list) and matched_skills:
                lines.append(f"   - Matched skills: {_fmt_list(matched_skills, lang)}")
            if explanation:
                lines.append(f"   - Explanation: {explanation}")
        else:
            lines.append(f"{idx}. **{cid}**")
            lines.append(f"   - Catégorie : {category}")
            lines.append(f"   - Score de pertinence : {score}")
            if isinstance(matched_skills, list) and matched_skills:
                lines.append(f"   - Compétences correspondantes : {_fmt_list(matched_skills, lang)}")
            if explanation:
                lines.append(f"   - Explication : {explanation}")

    return "\n".join(lines)


def _format_cv_analysis_section(
    cv_result: dict[str, Any],
    lang: str,
    *,
    is_first_search_candidate: bool = False,
) -> str:
    if lang == "en":
        header = (
            "### Detailed Analysis of the First Candidate"
            if is_first_search_candidate
            else "### Detailed CV Analysis"
        )
    else:
        header = (
            "### Analyse détaillée du premier candidat"
            if is_first_search_candidate
            else "### Analyse détaillée du CV"
        )

    status = cv_result.get("status")
    if status == "not_found":
        msg = (
            "The requested candidate was not found in the database."
            if lang == "en"
            else "Le candidat demandé est introuvable dans la base de données."
        )
        return f"{header}\n\n{msg}"
    if status not in {"ok", "success"}:
        msg = cv_result.get("message") or _fmt_missing(lang)
        return f"{header}\n\n{msg}"

    data = cv_result.get("data") if isinstance(cv_result.get("data"), dict) else {}
    cid = str(data.get("candidate_id") or "").strip() or _fmt_missing(lang)
    skills = _fmt_list(data.get("skills"), lang)
    esco = _fmt_list(data.get("esco_normalized_skills"), lang)
    exp = _fmt_experience(data.get("experience_years"), lang)
    edu = _fmt_list(data.get("education"), lang)

    if lang == "en":
        return "\n".join(
            [
                header,
                "",
                f"- **Candidate ID**: {cid}",
                f"- **Extracted skills**: {skills}",
                f"- **ESCO normalized skills**: {esco}",
                f"- **Professional experience**: {exp}",
                f"- **Education**: {edu}",
            ]
        )

    return "\n".join(
        [
            header,
            "",
            f"- **Identifiant** : {cid}",
            f"- **Compétences extraites** : {skills}",
            f"- **Compétences normalisées ESCO** : {esco}",
            f"- **Expérience professionnelle** : {exp}",
            f"- **Formation** : {edu}",
        ]
    )


def _format_conclusion_section(llm_reply: str, lang: str) -> str:
    header = "### Conclusion"
    cleaned = (llm_reply or "").strip()
    reminder = _HUMAN_DECISION_EN if lang == "en" else _HUMAN_DECISION_FR

    parts = [header, ""]
    if cleaned:
        parts.append(cleaned)
    if (
        "recruteur humain" not in cleaned.lower()
        and "human recruiter" not in cleaned.lower()
    ):
        if cleaned:
            parts.append("")
        parts.append(reminder)
    return "\n".join(parts)


def format_structured_response(
    tool_results: list[dict[str, Any]],
    llm_reply: str,
    user_language: str = "fr",
) -> str | None:
    """Build a deterministic structured reply for search_candidates and/or analyze_cv.

    Returns ``None`` when no structured formatting applies (e.g. non-search/CV
    tools, all tools unavailable/unauthorized, or no tool calls), leaving the
    existing agent reply untouched.
    """
    if not tool_results:
        return None

    # Do not override the unavailable/unauthorized fast-path message
    if all(r.get("status") in {"unavailable", "unauthorized"} for r in tool_results):
        return None

    search_res = next(
        (r for r in reversed(tool_results) if r.get("tool_name") == "search_candidates"),
        None,
    )
    cv_res = next(
        (r for r in reversed(tool_results) if r.get("tool_name") == "analyze_cv"),
        None,
    )

    if search_res is None and cv_res is None:
        return None

    lang = "en" if user_language == "en" else "fr"
    sections: list[str] = []

    if search_res is not None:
        sections.append(_format_search_section(search_res, lang))

    if cv_res is not None:
        sections.append(
            _format_cv_analysis_section(
                cv_res,
                lang,
                is_first_search_candidate=(search_res is not None),
            )
        )

    sections.append(_format_conclusion_section(llm_reply, lang))
    return "\n\n".join(sections)
