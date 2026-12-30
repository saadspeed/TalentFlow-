"""Le contrat : scénarios de l'équipe, document du frontend, absence de fuite."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import pytest

from backend.schemas.cv_analysis import CandidateAnalysis
from src.cv_analysis.service import public_analysis
from tests.cv_analysis.conftest import read_contract

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = read_contract("scenarios.json")


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s["id"])
def test_team_scenarios(analyze, scenario):
    result = public_analysis(analyze(scenario["text"], scenario["id"]))
    expected = read_contract(scenario["expected"])
    if "Mini-lexique" in scenario["rule"]:
        expected["esco_normalized_skills"] = result["esco_normalized_skills"]
        assert result["esco_normalized_skills"] == []
    assert result == expected


def test_internal_facts_match_the_agreed_format(analyze):
    expected = read_contract("faits_internes.json")
    facts = [json.loads(json.dumps(asdict(f))) for f in analyze(SCENARIOS[0]["text"]).facts]
    assert [{key: fact[key] for key in expected["facts"][0]} for fact in facts] == expected["facts"]


def test_fields_are_those_documented_for_the_frontend(analyze):
    """Échoue si C1 change la section 2 de frontend/API_CONTRACTS.md."""
    document = (ROOT / "frontend" / "API_CONTRACTS.md").read_text(encoding="utf-8")
    section = document.split("/api/candidates/{candidate_id}/analysis", 1)[1]
    example = json.loads(re.search(r"```json\s*(.*?)```", section, re.DOTALL)[1])
    assert set(example) == set(CandidateAnalysis.model_fields) == set(public_analysis(analyze("")))
    CandidateAnalysis.model_validate(example)


@pytest.mark.parametrize("years", [None, 0, 2.5])
def test_unknown_zero_and_decimal_durations_stay_distinct(years):
    body = {"candidate_id": "x", "skills": [], "esco_normalized_skills": [], "experience_years": years, "education": []}
    assert CandidateAnalysis.model_validate(body).model_dump()["experience_years"] == years


def test_public_view_never_carries_resume_text(analyze):
    text = "Contact Jeanne Martin. Python. Aucune expérience Docker."
    assert "Jeanne" not in json.dumps(public_analysis(analyze(text)), ensure_ascii=False)
