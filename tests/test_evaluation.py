"""Unit tests for ranking evaluation metrics (clearly labeled synthetic fixture)."""

from __future__ import annotations

import pytest

from src.matching.evaluation import (
    build_synthetic_software_test_fixture,
    evaluate_queries,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_metrics_perfect_ranking() -> None:
    ranked = ["a", "b", "c"]
    relevant = {"a", "b"}
    grades = {"a": 3.0, "b": 2.0, "c": 0.0}
    assert precision_at_k(ranked, relevant, k=2) == 1.0
    assert recall_at_k(ranked, relevant, k=2) == 1.0
    assert ndcg_at_k(ranked, grades, k=3) == pytest.approx(1.0, abs=1e-6)
    assert mean_reciprocal_rank(ranked, relevant) == 1.0


def test_metrics_imperfect_ranking() -> None:
    ranked = ["c", "b", "a"]
    relevant = {"a", "b"}
    grades = {"a": 3.0, "b": 1.0, "c": 0.0}
    assert precision_at_k(ranked, relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(ranked, relevant, k=2) == pytest.approx(0.5)
    assert mean_reciprocal_rank(ranked, relevant) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(ranked, grades, k=3) < 1.0


def test_evaluate_queries_flags_synthetic_fixture() -> None:
    fixtures = build_synthetic_software_test_fixture()
    summary = evaluate_queries(fixtures, k=2, relevance_threshold=1.0)
    assert summary["num_queries"] == 2
    assert summary["contains_synthetic_fixtures"] is True
    assert 0.0 <= float(summary["precision_at_k"]) <= 1.0
    assert 0.0 <= float(summary["recall_at_k"]) <= 1.0
    assert 0.0 <= float(summary["ndcg_at_k"]) <= 1.0
    assert 0.0 <= float(summary["mrr"]) <= 1.0
