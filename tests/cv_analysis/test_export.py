"""Le fichier lu par C2 (docs/search/INTEGRATION.md) et utile à C4."""

import json
import sys
from datetime import date
from pathlib import Path

import pytest

from src.cv_analysis import export, service
from src.cv_analysis.lexicon import DATA
from tests.cv_analysis.test_positions import OCCUPATIONS

TODAY = date(2026, 12, 1)
TEXT = (
    "Contact : personne@example.com\nExperience\nSoftware Developer, Acme, Jan 2020 - Jan 2021\n"
    "Software developer 2015 - 2016\nSkills\nPython, Docker. No experience with SQL Server.\n"
    "Education\nBachelor of Science, 2010 - 2014"
)


def _row(candidate_id, text):
    return {"candidate_id": candidate_id, "source_dataset": "test", "resume_text": text}


def test_profile_uses_the_keys_expected_by_search(lexicon):
    known, unknown = export.export_profiles([_row("c1", TEXT), _row("c2", "Python")], lexicon, OCCUPATIONS, TODAY)
    assert known["candidate_id"] == "c1"
    assert known["skills"] == ["Python", "Docker"]  # une compétence niée n'est jamais exportée
    assert known["esco_skill_ids"] == ["test-py"]
    assert known["job_titles"] == ["Software Developer"]
    assert len(known["education"]) == 1 and known["years_experience"] > 0
    assert unknown["years_experience"] is None and unknown["education"] == unknown["job_titles"] == []


def test_export_never_contains_the_resume_text(lexicon):
    (profile,) = export.export_profiles([_row("c1", TEXT)], lexicon, OCCUPATIONS, TODAY)
    assert not any(secret in json.dumps(profile) for secret in ("example.com", "Acme", "SQL Server"))


def test_command_writes_a_complete_file(tmp_path, monkeypatch):
    for folder in ("skills", "resumes"):
        (tmp_path / folder).mkdir()
    header = "preferred_label,alternative_labels"
    (tmp_path / "skills" / "esco_skills_clean.csv").write_text(f"skill_id,{header}\ns1,SQL,\n", encoding="utf-8-sig")
    (tmp_path / "skills" / "esco_occupations_clean.csv").write_text(f"occupation_id,{header}\no1,cook,\n", encoding="utf-8")
    (tmp_path / "resumes" / "resumes_clean.csv").write_text(
        "candidate_id,source_dataset,resume_text\ncand_1,test,SQL\n", encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", ["export", "--data", str(tmp_path)])
    export.main()
    (profile,) = json.loads((tmp_path / "resumes" / "candidates_enriched.json").read_text(encoding="utf-8"))
    assert profile["candidate_id"] == "cand_1" and profile["skills"] == ["SQL"]
    assert not list(tmp_path.rglob("*.tmp"))


def test_each_skill_keeps_its_own_identifier(lexicon):
    (profile,) = export.export_profiles([_row("c1", TEXT)], lexicon, OCCUPATIONS, TODAY)
    assert profile["skill_details"] == [
        {"name": "Python", "skill_id": "test-py", "esco_label": "Python (computer programming)"},
        {"name": "Docker", "skill_id": None, "esco_label": None},  # absent d'ESCO : null, jamais inventé
    ]


def test_the_text_alone_is_enough(lexicon, monkeypatch):
    monkeypatch.setattr(service, "load_lexicons", lambda: (lexicon, OCCUPATIONS))
    profile = service.analyze_cv(TEXT)
    assert profile.candidate_id is None
    assert export.search_profile(profile)["job_titles"] == ["Software Developer"]


@pytest.mark.skipif(not (DATA / "skills" / "esco_skills_clean.csv").exists(), reason="données ESCO absentes")
def test_the_published_example_is_up_to_date():
    folder = Path(__file__).parents[2] / "docs" / "cv_analysis" / "exemple"
    text = (folder / "cv.txt").read_text(encoding="utf-8")
    profile = service.analyze_cv(text, "cand_01482", reference=service.ARCHIVE_DATE)
    assert export.search_profile(profile) == json.loads((folder / "profil.json").read_text(encoding="utf-8"))
