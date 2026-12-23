"""Automated Pytest suite for TalentFlow AI preprocessing (Phases 1-6)."""

from __future__ import annotations

import pandas as pd

from scripts.preprocessing.clean_esco import _extract_uuid, _normalize_alt_labels
from scripts.preprocessing.clean_jobs import clean_job_text
from scripts.preprocessing.clean_resumes import (
    anonymize_resume_text,
    clean_text_preserve_tech,
    normalize_category,
)
from scripts.preprocessing.inspect_data import get_project_root
from scripts.preprocessing.validate_data import (
    validate_esco,
    validate_jobs,
    validate_resumes,
    validate_synthetic,
)


def test_clean_text_preserves_technical_tokens() -> None:
    raw = "Compétences:\xa0 C++, C#, .NET, Node.js, Python 3, Bac+5, 3 ans d'expérience.\r\n\r\n\r\nNaÃ¯ve Bayes"
    cleaned = clean_text_preserve_tech(raw)
    for token in ["C++", "C#", ".NET", "Node.js", "Python 3", "Bac+5", "3 ans d'expérience", "Naïve Bayes"]:
        assert token in cleaned


def test_normalize_category_unifies_formats() -> None:
    assert normalize_category("Advocate") == "ADVOCATE"
    assert normalize_category("ADVOCATE") == "ADVOCATE"
    assert normalize_category("INFORMATION-TECHNOLOGY") == "INFORMATION_TECHNOLOGY"
    assert normalize_category("Data Science") == "DATA_SCIENCE"


def test_anonymize_resume_text_masks_pii() -> None:
    sample = "Name: Jean Dupont\nEmail: jean.dupont@example.com\nPhone: +33 6 12 34 56 78\nWeb: https://linkedin.com/in/jdupont"
    masked, counts = anonymize_resume_text(sample)
    assert "jean.dupont@example.com" not in masked
    assert "https://linkedin.com/in/jdupont" not in masked
    assert "+33 6 12 34 56 78" not in masked
    assert "[EMAIL]" in masked
    assert "[URL]" in masked
    assert "[PHONE]" in masked
    assert "[NAME]" in masked
    assert counts["emails_masked"] == 1
    assert counts["urls_masked"] == 1
    assert counts["phones_masked"] == 1


def test_clean_job_text_preserves_content() -> None:
    raw = "Senior   C++ / .NET   Developer\r\n\r\n\r\nExperience: 5+ years."
    cleaned = clean_job_text(raw)
    assert "C++ / .NET" in cleaned
    assert "5+ years." in cleaned
    assert "\r" not in cleaned


def test_esco_helpers() -> None:
    uri = "http://data.europa.eu/esco/skill/11dc8e6b-dffa-42e4-9de1-c47293a848ff"
    assert _extract_uuid(uri) == "11dc8e6b-dffa-42e4-9de1-c47293a848ff"
    assert _normalize_alt_labels("Python\npython\nPython 3") == "Python | Python 3"


def test_processed_resumes_contract() -> None:
    root = get_project_root()
    res = validate_resumes(root / "data" / "processed" / "resumes" / "resumes_clean.csv")
    assert res["passed"], f"Resume validation failed: {res['checks']}"


def test_processed_jobs_contract() -> None:
    root = get_project_root()
    res = validate_jobs(root / "data" / "processed" / "job_descriptions" / "job_descriptions_clean.csv")
    assert res["passed"], f"Jobs validation failed: {res['checks']}"


def test_processed_esco_contract() -> None:
    root = get_project_root()
    res = validate_esco(root / "data" / "processed" / "skills")
    assert res["passed"], f"ESCO validation failed: {res['checks']}"


def test_processed_synthetic_contract() -> None:
    root = get_project_root()
    res = validate_synthetic(root / "data" / "processed" / "synthetic" / "synthetic_candidates_clean.parquet")
    assert res["passed"], f"Synthetic validation failed: {res['checks']}"
