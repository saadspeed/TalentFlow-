"""Génération d'explications simples et vérifiables pour les résultats de recherche.

Aucune décision automatique d'embauche ou de rejet, et aucun critère sensible
ou discriminatoire n'est utilisé dans les explications.
"""

from __future__ import annotations

from src.search.schemas import CandidateProfile
from src.search.text_processing import extract_known_skills, tokenize_cv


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

    # Compétences techniques connues présentes dans la requête ET le CV
    query_skills = extract_known_skills(query)
    doc_skills_set = set(extract_known_skills(candidate.resume_text))
    if candidate.skills:
        doc_skills_set.update(candidate.skills)
    doc_skills_lower = {s.lower() for s in doc_skills_set}

    matched_skills: list[str] = [s for s in query_skills if s.lower() in doc_skills_lower]
    # Compléter avec quelques compétences présentes dans le CV si peu de correspondances directes
    if len(matched_skills) < 5:
        for skill in sorted(doc_skills_set):
            if skill not in matched_skills:
                matched_skills.append(skill)
            if len(matched_skills) >= 5:
                break

    parts: list[str] = []
    if matched_skills and query_skills:
        direct_skills = [s for s in query_skills if s.lower() in doc_skills_lower]
        if direct_skills:
            parts.append(f"Correspondance sur les compétences : {', '.join(direct_skills[:max_terms])}.")

    if not parts and matched_terms:
        parts.append(f"Termes communs identifiés : {', '.join(matched_terms[:max_terms])}.")

    if mode == "semantic" or (mode == "hybrid" and semantic_score_normalized >= 0.5):
        parts.append("Forte proximité sémantique (embeddings multilingues E5).")
    elif mode == "bm25":
        parts.append("Classement lexical basé sur BM25Okapi.")
    elif mode == "hybrid" and bm25_score_normalized >= 0.5:
        parts.append("Bonne pertinence lexicale (BM25).")

    if not parts:
        parts.append("Pertinence estimée par similarité globale avec la requête.")

    return " ".join(parts), matched_terms[:max_terms], matched_skills[:max_terms]
