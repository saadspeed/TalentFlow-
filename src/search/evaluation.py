"""Métriques d'évaluation scientifique pour le module de recherche (IR).

Critère principal d'équipe : Recall@5.
Métriques secondaires : Precision@5, Precision@10, Recall@10, MRR, NDCG@10,
ainsi que les latences (moyenne, médiane, P95).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Proportion de documents pertinents parmi les `k` premiers résultats."""
    if k <= 0:
        return 0.0
    top = ranked_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / float(k)


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Proportion de documents pertinents retrouvés dans les `k` premiers résultats."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top = ranked_ids[:k]
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / float(len(relevant_ids))


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: set[str]) -> float:
    """Inverse du rang du premier document pertinent (0 si absent)."""
    for idx, cid in enumerate(ranked_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / float(idx)
    return 0.0


def ndcg_at_k(
    ranked_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain à `k` (gains gradués supportés)."""
    if k <= 0 or not relevance_grades:
        return 0.0

    def _dcg(ids: Sequence[str]) -> float:
        total = 0.0
        for idx, cid in enumerate(ids[:k], start=1):
            rel = float(relevance_grades.get(cid, 0.0))
            if rel > 0:
                total += (2.0**rel - 1.0) / math.log2(idx + 1)
        return total

    dcg = _dcg(ranked_ids)
    ideal_ids = sorted(relevance_grades.keys(), key=lambda x: -float(relevance_grades[x]))
    idcg = _dcg(ideal_ids)
    if idcg <= 0:
        return 0.0
    return dcg / idcg


def category_precision_at_k(
    ranked_categories: Sequence[str | None],
    expected_categories: set[str],
    k: int,
) -> float:
    """Évaluation indirecte provisoire : proportion des Top K dans la catégorie attendue."""
    if k <= 0 or not expected_categories:
        return 0.0
    top = ranked_categories[:k]
    if not top:
        return 0.0
    hits = sum(1 for cat in top if cat in expected_categories)
    return hits / float(k)


def summarize_latencies(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Calcule moyenne, médiane, P95, min et max des latences en millisecondes."""
    if not latencies_ms:
        return {"count": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


@dataclass(frozen=True)
class EvaluationSummary:
    """Résumé agrégé d'une évaluation sur un ensemble de requêtes."""

    method: str
    split: str
    num_queries: int
    precision_at_5: float
    precision_at_10: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_10: float
    evaluation_type: str  # "human_annotated" ou "indirect_category_proxy"
    latency: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "split": self.split,
            "num_queries": self.num_queries,
            "precision_at_5": round(self.precision_at_5, 4),
            "precision_at_10": round(self.precision_at_10, 4),
            "recall_at_5": round(self.recall_at_5, 4),
            "recall_at_10": round(self.recall_at_10, 4),
            "mrr": round(self.mrr, 4),
            "ndcg_at_10": round(self.ndcg_at_10, 4),
            "evaluation_type": self.evaluation_type,
            "latency": {k: round(v, 3) if isinstance(v, float) else v for k, v in self.latency.items()},
        }


def evaluate_ranked_results(
    per_query_ranked: Sequence[Sequence[str]],
    per_query_relevance: Sequence[Mapping[str, float]],
    *,
    method: str,
    split: str = "test",
    evaluation_type: str = "human_annotated",
    latencies_ms: Sequence[float] = (),
) -> EvaluationSummary:
    """Calcule les métriques moyennes sur un ensemble de requêtes annotées."""
    n = len(per_query_ranked)
    if n == 0 or n != len(per_query_relevance):
        raise ValueError("Les listes de résultats et de pertinence doivent être non vides et de même longueur.")

    p5, p10, r5, r10, mrr_vals, ndcg10 = [], [], [], [], [], []
    for ranked, rel_map in zip(per_query_ranked, per_query_relevance):
        relevant_ids = {cid for cid, score in rel_map.items() if float(score) > 0}
        p5.append(precision_at_k(ranked, relevant_ids, 5))
        p10.append(precision_at_k(ranked, relevant_ids, 10))
        r5.append(recall_at_k(ranked, relevant_ids, 5))
        r10.append(recall_at_k(ranked, relevant_ids, 10))
        mrr_vals.append(reciprocal_rank(ranked, relevant_ids))
        ndcg10.append(ndcg_at_k(ranked, rel_map, 10))

    return EvaluationSummary(
        method=method,
        split=split,
        num_queries=n,
        precision_at_5=float(np.mean(p5)),
        precision_at_10=float(np.mean(p10)),
        recall_at_5=float(np.mean(r5)),
        recall_at_10=float(np.mean(r10)),
        mrr=float(np.mean(mrr_vals)),
        ndcg_at_10=float(np.mean(ndcg10)),
        evaluation_type=evaluation_type,
        latency=summarize_latencies(latencies_ms),
    )
