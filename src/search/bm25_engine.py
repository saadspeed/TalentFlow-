"""Moteur de recherche lexicale BM25Okapi adapté aux CV."""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi

from src.search.config import DEFAULT_CONFIG, SearchConfig
from src.search.schemas import CandidateProfile
from src.search.text_processing import normalize_category_value, tokenize_cv

logger = logging.getLogger(__name__)


class BM25SearchEngine:
    """Index lexical BM25 construit une seule fois et réutilisé à chaque requête."""

    def __init__(
        self,
        candidates: list[CandidateProfile],
        *,
        k1: float = DEFAULT_CONFIG.bm25_k1,
        b: float = DEFAULT_CONFIG.bm25_b,
        config: SearchConfig = DEFAULT_CONFIG,
    ) -> None:
        self.config = config
        self.k1 = float(k1)
        self.b = float(b)
        self.candidates = list(candidates)
        self.candidate_ids: list[str] = [c.candidate_id for c in self.candidates]
        self.categories: list[str | None] = [
            normalize_category_value(c.category) for c in self.candidates
        ]
        self.tokenized_corpus: list[list[str]] = [
            tokenize_cv(self._build_document_text(c), include_phrases=True)
            for c in self.candidates
        ]

        # Protection si le corpus est vide
        if self.tokenized_corpus and any(len(doc) > 0 for doc in self.tokenized_corpus):
            self._bm25: BM25Okapi | None = BM25Okapi(
                self.tokenized_corpus,
                k1=self.k1,
                b=self.b,
            )
        else:
            self._bm25 = None

        logger.info(
            "Index BM25 initialisé : %d documents (k1=%.2f, b=%.2f)",
            len(self.candidates),
            self.k1,
            self.b,
        )

    @staticmethod
    def _build_document_text(candidate: CandidateProfile) -> str:
        """Assemble le texte indexable d'un candidat (CV + champs enrichis optionnels)."""
        parts = [candidate.resume_text or ""]
        if candidate.skills:
            parts.append(" ".join(candidate.skills))
        if candidate.job_titles:
            parts.append(" ".join(candidate.job_titles))
        if candidate.education:
            parts.append(" ".join(candidate.education))
        return " \n ".join(part for part in parts if part)

    def get_scores(self, query: str) -> np.ndarray:
        """Retourne le vecteur brut des scores BM25 pour tout le corpus."""
        n_docs = len(self.candidates)
        if n_docs == 0 or self._bm25 is None:
            return np.zeros(n_docs, dtype=np.float32)

        query_tokens = tokenize_cv(query, include_phrases=True)
        if not query_tokens:
            return np.zeros(n_docs, dtype=np.float32)

        scores = self._bm25.get_scores(query_tokens)
        return np.asarray(scores, dtype=np.float32)

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        category: str | None = None,
        allowed_candidate_ids: Iterable[str] | None = None,
        include_zero_matches: bool = False,
    ) -> list[tuple[str, float]]:
        """Effectue une recherche lexicale Top K avec filtre de catégorie optionnel.

        Le classement est déterministe : score décroissant puis `candidate_id` croissant.
        Les scores BM25 sont des scores de classement relatifs (non probabilistes).
        Par défaut (`include_zero_matches=False`), les candidats sans correspondance
        lexicale (`score <= 0`) ne sont pas retournés.
        """
        if not query or not query.strip() or top_k <= 0 or not self.candidates:
            return []

        norm_category = normalize_category_value(category)
        allowed_set = set(allowed_candidate_ids) if allowed_candidate_ids is not None else None
        raw_scores = self.get_scores(query)

        scored: list[tuple[str, float]] = []
        for idx, score in enumerate(raw_scores):
            cid = self.candidate_ids[idx]
            if allowed_set is not None and cid not in allowed_set:
                continue
            if norm_category is not None and self.categories[idx] != norm_category:
                continue
            val = float(score)
            if not np.isfinite(val):
                val = 0.0
            if not include_zero_matches and val <= 0.0:
                continue
            scored.append((cid, val))

        # Tri déterministe : score décroissant, identifiant croissant
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]
