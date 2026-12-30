"""Fusion hybride des résultats BM25 et sémantiques (E5 + FAISS).

Méthodes implémentées :
1. Fusion pondérée avec normalisation min-max robuste :
   `score_hybride = alpha * score_semantique_norm + (1 - alpha) * score_lexical_norm`
2. Reciprocal Rank Fusion (RRF) :
   `score_rrf = sum(w_i / (k + rang_i))`
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence


@dataclass(frozen=True)
class FusedScore:
    """Détail des scores avant et après fusion pour un candidat."""

    candidate_id: str
    score: float
    bm25_score: float
    semantic_score: float
    bm25_score_normalized: float
    semantic_score_normalized: float


def _sanitize_score(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return float(value)


def normalize_score_map(scores: dict[str, float]) -> dict[str, float]:
    """Normalise un dictionnaire de scores dans [0, 1] sans division par zéro.

    Cas gérés explicitement :
    - Dictionnaire vide -> `{}`
    - Scores constants (max == min) -> `1.0` si valeur > 0, sinon `0.0`
    - Valeurs NaN/Inf -> remplacées par `0.0`
    - Scores négatifs -> décalés proprement par `min`
    """
    if not scores:
        return {}

    cleaned = {cid: _sanitize_score(val) for cid, val in scores.items()}
    values = list(cleaned.values())
    min_val = min(values)
    max_val = max(values)
    span = max_val - min_val

    if span <= 1e-12:
        const_norm = 1.0 if max_val > 0 else 0.0
        return {cid: const_norm for cid in cleaned}

    return {cid: (val - min_val) / span for cid, val in cleaned.items()}


def _deduplicate_best(results: Sequence[tuple[str, float]]) -> dict[str, float]:
    """Déduplique une liste `(candidate_id, score)` en conservant le meilleur score."""
    best: dict[str, float] = {}
    for cid, score in results:
        clean_score = _sanitize_score(score)
        prev = best.get(cid)
        if prev is None or clean_score > prev:
            best[cid] = clean_score
    return best


def fuse_weighted(
    bm25_results: Sequence[tuple[str, float]],
    semantic_results: Sequence[tuple[str, float]],
    *,
    alpha: float = 0.65,
    top_k: int = 10,
) -> list[FusedScore]:
    """Fusion pondérée entre BM25 et E5 + FAISS après normalisation min-max.

    Args:
        bm25_results: Liste `(candidate_id, score_bm25)`.
        semantic_results: Liste `(candidate_id, score_cosinus)`.
        alpha: Poids de la composante sémantique dans `[0, 1]`.
        top_k: Nombre maximum de résultats retournés.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha doit être compris entre 0 et 1, reçu : {alpha}")
    if top_k <= 0:
        return []

    bm25_map = _deduplicate_best(bm25_results)
    sem_map = _deduplicate_best(semantic_results)

    all_ids = sorted(set(bm25_map.keys()) | set(sem_map.keys()))
    if not all_ids:
        return []

    bm25_norm = normalize_score_map(bm25_map)
    sem_norm = normalize_score_map(sem_map)

    fused: list[FusedScore] = []
    for cid in all_ids:
        b_raw = bm25_map.get(cid, 0.0)
        s_raw = sem_map.get(cid, 0.0)
        b_n = bm25_norm.get(cid, 0.0)
        s_n = sem_norm.get(cid, 0.0)
        score = alpha * s_n + (1.0 - alpha) * b_n
        fused.append(
            FusedScore(
                candidate_id=cid,
                score=float(score),
                bm25_score=float(b_raw),
                semantic_score=float(s_raw),
                bm25_score_normalized=float(b_n),
                semantic_score_normalized=float(s_n),
            )
        )

    # Tri déterministe : score hybride décroissant, sémantique décroissant, id croissant
    fused.sort(key=lambda item: (-item.score, -item.semantic_score, item.candidate_id))
    return fused[:top_k]


def fuse_rrf(
    bm25_results: Sequence[tuple[str, float]],
    semantic_results: Sequence[tuple[str, float]],
    *,
    alpha: float = 0.65,
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[FusedScore]:
    """Reciprocal Rank Fusion (RRF) pondérée entre BM25 et E5 + FAISS.

    `score_rrf = alpha / (rrf_k + rank_sem) + (1 - alpha) / (rrf_k + rank_bm25)`
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha doit être compris entre 0 et 1, reçu : {alpha}")
    if rrf_k <= 0:
        raise ValueError(f"rrf_k doit être strictement positif, reçu : {rrf_k}")
    if top_k <= 0:
        return []

    bm25_map = _deduplicate_best(bm25_results)
    sem_map = _deduplicate_best(semantic_results)

    bm25_ranked = sorted(bm25_map.items(), key=lambda x: (-x[1], x[0]))
    sem_ranked = sorted(sem_map.items(), key=lambda x: (-x[1], x[0]))

    bm25_ranks = {cid: rank for rank, (cid, _) in enumerate(bm25_ranked, start=1)}
    sem_ranks = {cid: rank for rank, (cid, _) in enumerate(sem_ranked, start=1)}

    all_ids = sorted(set(bm25_map.keys()) | set(sem_map.keys()))
    if not all_ids:
        return []

    bm25_norm = normalize_score_map(bm25_map)
    sem_norm = normalize_score_map(sem_map)

    fused: list[FusedScore] = []
    max_possible = 1.0 / (rrf_k + 1)
    for cid in all_ids:
        r_score = 0.0
        if cid in sem_ranks:
            r_score += alpha / (rrf_k + sem_ranks[cid])
        if cid in bm25_ranks:
            r_score += (1.0 - alpha) / (rrf_k + bm25_ranks[cid])
        # Normalisation sur [0, 1] par rapport au score RRF théorique maximal
        scaled_score = r_score / max_possible if max_possible > 0 else 0.0
        fused.append(
            FusedScore(
                candidate_id=cid,
                score=float(scaled_score),
                bm25_score=float(bm25_map.get(cid, 0.0)),
                semantic_score=float(sem_map.get(cid, 0.0)),
                bm25_score_normalized=float(bm25_norm.get(cid, 0.0)),
                semantic_score_normalized=float(sem_norm.get(cid, 0.0)),
            )
        )

    fused.sort(key=lambda item: (-item.score, -item.semantic_score, item.candidate_id))
    return fused[:top_k]


def fuse_results(
    bm25_results: Sequence[tuple[str, float]],
    semantic_results: Sequence[tuple[str, float]],
    *,
    method: Literal["weighted", "rrf"] = "weighted",
    alpha: float = 0.65,
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[FusedScore]:
    """Point d'entrée unifié de fusion hybride."""
    if method == "weighted":
        return fuse_weighted(bm25_results, semantic_results, alpha=alpha, top_k=top_k)
    if method == "rrf":
        return fuse_rrf(bm25_results, semantic_results, alpha=alpha, rrf_k=rrf_k, top_k=top_k)
    raise ValueError(f"Méthode de fusion inconnue : {method!r} (attendue : 'weighted' ou 'rrf').")
