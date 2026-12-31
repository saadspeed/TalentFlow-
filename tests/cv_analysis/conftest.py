"""Lexique fictif injecté. Aucun test ne lit la base ; seul l'exemple publié lit un vrai CV."""

import json
import os
from datetime import date
from pathlib import Path

import pytest

# backend.database exige cette variable à l'import. Adresse volontairement injoignable :
# définie ici, elle est prioritaire sur .env et protège la base de l'équipe.
os.environ["DATABASE_URL"] = "postgresql://test:test@127.0.0.1:1/test"

from src.cv_analysis.lexicon import Lexicon  # noqa: E402
from src.cv_analysis.service import analyze_cv  # noqa: E402

CONTRACTS = Path(__file__).parent / "contracts"
REFERENCE = date(2026, 12, 1)

ESCO_ROWS = [
    ("test-py", "Python (computer programming)", "Python3 | Python 3k"),
    ("test-sql", "SQL", "Structured Query Language"),
    ("test-ss", "SQL Server", "MS SQL Server"),
    ("test-java", "Java (computer programming)", None),
    ("test-js", "JavaScript", ""),
    ("test-r", "R", ""),
    ("test-pm", "manage projects", "project management"),
    ("test-pm2", "project management principles", "project management"),
]
EXTRA_TERMS = [
    ("Docker",), ("Kubernetes", "K8s"), ("AWS",), ("Go", "Golang"), ("Rust",), ("Excel",),
    ("PostgreSQL", "Postgres"), ("C++",), ("C#",), (".NET", "dotnet"), ("Node.js", "NodeJS"),
]  # fmt: skip


def read_contract(name: str):
    return json.loads((CONTRACTS / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def lexicon() -> Lexicon:
    rows = [
        {"skill_id": i, "preferred_label": label, "alternative_labels": aliases} for i, label, aliases in ESCO_ROWS
    ]
    return Lexicon.from_rows(rows, EXTRA_TERMS)


@pytest.fixture
def analyze(lexicon):
    return lambda text, candidate_id="fixture": analyze_cv(text, candidate_id, lexicon, REFERENCE)
