"""Génération d'explications simples et vérifiables pour les résultats de recherche.

Aucune décision automatique d'embauche ou de rejet, et aucun critère sensible
ou discriminatoire n'est utilisé dans les explications.
"""

from __future__ import annotations

from src.search.schemas import CandidateProfile
from src.search.text_processing import (
    extract_known_skills,
    skills_match_exact,
    text_contains_skill,
    tokenize_cv,
)


def build_match_explanation(
    query: str,
    candidate: CandidateProfile,
    *,
    bm25_score_normalized: float = 0.0,
    semantic_score_normalized: float = 0.0,
    mode: str = "hybrid",
    max_terms: int = 6,
) -> tuple[str, list[str], list[str]]:
    """Construit une explication factuelle et les listes de termes/compétences correspondants.

    Règles strictes :
    - `matched_skills` contient UNIQUEMENT les compétences demandées dans la requête
      qui sont réellement présentes et attestées dans le profil du candidat
      (aucun remplissage artificiel avec des compétences non demandées).
    - Les compétences niées ou simplement prévues en formation future sont exclues.
    - Les compétences normalisées du module 3 (`candidate.skills`) sont prioritaires.

    Returns:
        Tuple `(explanation, matched_terms, matched_skills)`.
    """
    query_tokens = tokenize_cv(query, include_phrases=False, drop_query_stopwords=True)
    doc_tokens = set(tokenize_cv(candidate.resume_text, include_phrases=True, drop_query_stopwords=False))

    # Termes de la requête effectivement retrouvés dans le CV
    matched_terms: list[str] = []
    seen_terms: set[str] = set()
    for tok in query_tokens:
        if len(tok) < 2:
            continue
        if tok in doc_tokens and tok not in seen_terms:
            seen_terms.add(tok)
            matched_terms.append(tok)

    # Compétences demandées dans la requête ET réellement attestées chez le candidat
    query_skills = extract_known_skills(query)
    matched_skills: list[str] = []
    for q_skill in query_skills:
        in_structured = bool(candidate.skills) and any(
            skills_match_exact(q_skill, cs) for cs in candidate.skills
        )
        in_text_attested = text_contains_skill(
            candidate.resume_text,
            q_skill,
            require_attested=True,
        )
        if in_structured or in_text_attested:
            if q_skill not in matched_skills:
                matched_skills.append(q_skill)

    parts: list[str] = []
    if matched_skills:
        parts.append(f"Correspondance attestée sur les compétences : {', '.join(matched_skills[:max_terms])}.")

    if not parts and matched_terms:
        parts.append(f"Termes communs identifiés : {', '.join(matched_terms[:max_terms])}.")

    if mode == "semantic" or (mode == "hybrid" and semantic_score_normalized >= 0.5):
        parts.append("Forte proximité sémantique (embeddings multilingues E5).")
    elif mode == "bm25":
        parts.append("Classement lexical basé sur BM25Okapi.")
    elif mode == "hybrid" and bm25_score_normalized >= 0.5:
        parts.append("Bonne pertinence lexicale (BM25).")

    if not parts:
        parts.append("Pertinence relative estimée par similarité globale avec la requête.")

    return " ".join(parts), matched_terms[:max_terms], matched_skills[:max_terms]
