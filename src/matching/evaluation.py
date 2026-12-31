"""Ranking evaluation metrics interface for Modules 4 and 5.

IMPORTANT LIMITATION:
Annotated human ground-truth candidate-job relevance judgments are NOT yet
available in this repository. Do NOT fabricate real evaluation claims.
Use `build_synthetic_software_test_fixture()` strictly for software verification
of the metric computations — never as empirical recruitment performance evidence.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationQuery:
    """Single job query with ranked candidate predictions and relevance grades."""

    job_id: str
    ranked_candidate_ids: list[str]
    relevance_grades: dict[str, float]  # e.g., {cand_id: 0/1/2/3}
    is_synthetic_fixture: bool = False


def precision_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Fraction of the top-K recommended candidates that are relevant."""
    if k <= 0:
        raise ValueError("k must be positive.")
    top = list(ranked_ids)[:k]
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / k


def recall_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Fraction of all relevant candidates retrieved within the top-K results."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not relevant_ids:
        return 0.0
    top = list(ranked_ids)[:k]
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / len(relevant_ids)


def dcg_at_k(
    ranked_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int,
) -> float:
    """Discounted Cumulative Gain at K using graded relevance."""
    if k <= 0:
        raise ValueError("k must be positive.")
    total = 0.0
    for idx, cid in enumerate(list(ranked_ids)[:k], start=1):
        rel = float(relevance_grades.get(cid, 0.0))
        if rel > 0:
            total += (2.0**rel - 1.0) / math.log2(idx + 1)
    return total


def ndcg_at_k(
    ranked_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at K in [0, 1]."""
    if k <= 0:
        raise ValueError("k must be positive.")
    ideal_grades = sorted((float(g) for g in relevance_grades.values() if g > 0), reverse=True)[:k]
    if not ideal_grades:
        return 0.0
    idcg = sum((2.0**rel - 1.0) / math.log2(idx + 1) for idx, rel in enumerate(ideal_grades, start=1))
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(ranked_ids, relevance_grades, k) / idcg


def mean_reciprocal_rank(
    ranked_ids: Sequence[str],
    relevant_ids: set[str],
) -> float:
    """Reciprocal rank of the first relevant candidate (0.0 if none retrieved)."""
    for idx, cid in enumerate(ranked_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / idx
    return 0.0


def evaluate_queries(
    queries: Sequence[EvaluationQuery],
    k: int = 10,
    relevance_threshold: float = 1.0,
) -> dict[str, float | int | bool]:
    """Compute macro-averaged Precision@K, Recall@K, NDCG@K, and MRR across queries."""
    if not queries:
        raise ValueError("At least one EvaluationQuery is required.")
    if k <= 0:
        raise ValueError("k must be positive.")

    p_scores: list[float] = []
    r_scores: list[float] = []
    n_scores: list[float] = []
    mrr_scores: list[float] = []

    for q in queries:
        relevant_set = {
            cid for cid, grade in q.relevance_grades.items() if grade >= relevance_threshold
        }
        p_scores.append(precision_at_k(q.ranked_candidate_ids, relevant_set, k))
        r_scores.append(recall_at_k(q.ranked_candidate_ids, relevant_set, k))
        n_scores.append(ndcg_at_k(q.ranked_candidate_ids, q.relevance_grades, k))
        mrr_scores.append(mean_reciprocal_rank(q.ranked_candidate_ids, relevant_set))

    count = len(queries)
    return {
        "k": k,
        "num_queries": count,
        "contains_synthetic_fixtures": any(q.is_synthetic_fixture for q in queries),
        "precision_at_k": round(sum(p_scores) / count, 4),
        "recall_at_k": round(sum(r_scores) / count, 4),
        "ndcg_at_k": round(sum(n_scores) / count, 4),
        "mrr": round(sum(mrr_scores) / count, 4),
    }


def build_synthetic_software_test_fixture() -> list[EvaluationQuery]:
    """Return a tiny SYNTHETIC fixture strictly for unit-testing metric code.

    NOT real ground truth and NOT evidence of model matching quality.
    """
    return [
        EvaluationQuery(
            job_id="fixture_job_1",
            ranked_candidate_ids=["c_strong", "c_weak", "c_partial", "c_none"],
            relevance_grades={"c_strong": 3.0, "c_partial": 2.0, "c_weak": 1.0, "c_none": 0.0},
            is_synthetic_fixture=True,
        ),
        EvaluationQuery(
            job_id="fixture_job_2",
            ranked_candidate_ids=["c_none", "c_strong", "c_partial", "c_weak"],
            relevance_grades={"c_strong": 3.0, "c_partial": 1.0, "c_weak": 0.0, "c_none": 0.0},
            is_synthetic_fixture=True,
        ),
    ]
