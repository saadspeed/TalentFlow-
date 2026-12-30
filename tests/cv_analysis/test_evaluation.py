"""Les métriques elles-mêmes sont vérifiées sur un exemple calculé à la main."""

from datetime import date
from pathlib import Path

import pytest

from src.cv_analysis.evaluation import Counts, _accepted, evaluate, read_jsonl

SETS = Path(__file__).parent / "evaluation"


def test_metrics_on_the_example_of_the_report():
    counts = Counts(tp=8, fp=1, fn=2)
    assert counts.precision == pytest.approx(8 / 9)
    assert counts.recall == pytest.approx(0.8)
    assert counts.f1 == pytest.approx(16 / 19)


def test_undefined_metrics_are_none_not_zero():
    assert (Counts().precision, Counts().recall, Counts().f1) == (None, None, None)


def test_evaluate_counts_each_kind_of_error(lexicon):
    gold = [
        {
            "id": "1", "lang": "fr", "domain": "IT", "text": "Python, SQL. Mission de 2021-01 à 2022-01. MBA.",
            "skills": ["Python", "Cobol"], "esco": {"Python": "test-py", "Cobol": None},
            "experience_months": 10, "education": [["MBA", "in_progress"]],
        },
        {
            "id": "2", "lang": "fr", "domain": "IT", "text": "Mission de 2021-01 à 2022-01.",
            "skills": [], "experience_months": None, "education": [["Licence", "stated"]],
        },
    ]  # fmt: skip
    result = evaluate(gold, lexicon, _accepted, date(2026, 12, 1))
    assert (result["skills"]["tp"], result["skills"]["fp"], result["skills"]["fn"]) == (1, 1, 1)
    assert (result["esco"]["tp"], result["esco"]["fp"], result["esco"]["fn"]) == (1, 1, 0)
    assert result["experience"] == {"known": 1, "answered": 1, "mae_months": 2, "invented": 1}
    assert (result["education"]["tp"], result["education"]["fn"], result["education"]["wrong_status"]) == (1, 1, 1)


@pytest.mark.parametrize("name", ["dev", "blind"])
def test_annotations_are_consistent(name):
    rows = read_jsonl(SETS / f"{name}.jsonl")
    assert len({row["id"] for row in rows}) == len(rows) == 12
    for row in rows:
        assert set(row["esco"]) == set(row["skills"])
        assert all(label in row["text"] for label in row["skills"])
