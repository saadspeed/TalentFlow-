"""Filtres structurés pour le moteur de recherche.

Supporte immédiatement :
- `category` (catégorie professionnelle `UPPER_SNAKE_CASE`)

Prépare la compatibilité sans inventer de données avec le module 3 (Yassir) :
- `skills` (compétences extraites/normalisées)
- `min_years_experience` (années d'expérience minimales)
- `education` (formation)
- `job_title` (intitulé de métier)

Aucun critère sensible ou discriminatoire n'est utilisé.
"""

from __future__ import annotations

from typing import Sequence

from src.search.schemas import CandidateProfile, SearchFilters
from src.search.text_processing import normalize_category_value, normalize_text


def parse_filters(raw_filters: SearchFilters | dict | None) -> SearchFilters:
    """Convertit un dictionnaire ou un objet `SearchFilters` en `SearchFilters` validé."""
    if raw_filters is None:
        return SearchFilters()
    if isinstance(raw_filters, SearchFilters):
        return raw_filters
    if isinstance(raw_filters, dict):
        # Support de quelques alias simples (ex: experience_min)
        data = dict(raw_filters)
        if "experience_min" in data and "min_years_experience" not in data:
            data["min_years_experience"] = data.pop("experience_min")
        if "years_experience" in data and "min_years_experience" not in data:
            data["min_years_experience"] = data.pop("years_experience")
        if "job_titles" in data and "job_title" not in data:
            titles = data.pop("job_titles")
            if isinstance(titles, list) and titles:
                data["job_title"] = titles[0]
            elif isinstance(titles, str):
                data["job_title"] = titles
        return SearchFilters(**data)
    raise TypeError(f"Type de filtres non supporté : {type(raw_filters).__name__}")


def has_active_filters(filters: SearchFilters) -> bool:
    """Indique si au moins un filtre structuré est actif."""
    return any(
        [
            filters.category is not None,
            bool(filters.skills),
            filters.min_years_experience is not None,
            filters.education is not None,
            filters.job_title is not None,
        ]
    )


def candidate_matches_filters(candidate: CandidateProfile, filters: SearchFilters) -> bool:
    """Vérifie si un candidat satisfait tous les filtres actifs."""
    if filters.category is not None:
        req_cat = normalize_category_value(filters.category)
        cand_cat = normalize_category_value(candidate.category)
        if req_cat and cand_cat != req_cat:
            return False

    if filters.skills:
        # Utilise en priorité les compétences structurées du module 3 ;
        # si absentes, vérifie les termes présents dans le texte du CV.
        cand_skills_norm = {normalize_text(s) for s in candidate.skills if s}
        cand_text_norm = normalize_text(candidate.resume_text)
        for req_skill in filters.skills:
            req_norm = normalize_text(req_skill)
            if not req_norm:
                continue
            if cand_skills_norm:
                if not any(req_norm in sk or sk in req_norm for sk in cand_skills_norm):
                    return False
            else:
                if req_norm not in cand_text_norm:
                    return False

    if filters.min_years_experience is not None:
        # Ne jamais inventer les années d'expérience manquantes
        if candidate.years_experience is None:
            return False
        if candidate.years_experience < filters.min_years_experience:
            return False

    if filters.education is not None:
        if not candidate.education:
            return False
        edu_req = normalize_text(filters.education)
        if not any(edu_req in normalize_text(item) for item in candidate.education):
            return False

    if filters.job_title is not None:
        if not candidate.job_titles:
            return False
        title_req = normalize_text(filters.job_title)
        if not any(title_req in normalize_text(item) for item in candidate.job_titles):
            return False

    return True


def filter_candidate_ids(
    candidates: Sequence[CandidateProfile],
    filters: SearchFilters,
) -> set[str] | None:
    """Retourne l'ensemble des `candidate_id` autorisés, ou `None` si aucun filtre actif."""
    if not has_active_filters(filters):
        return None
    return {c.candidate_id for c in candidates if candidate_matches_filters(c, filters)}
