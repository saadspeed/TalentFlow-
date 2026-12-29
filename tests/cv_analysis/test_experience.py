"""Durées : chevauchements, inconnues, études et stages écartés."""

from datetime import date

import pytest

from src.cv_analysis.domain import ExperienceStatus, PeriodKind
from src.cv_analysis.service import analyze_candidate


def test_overlapping_missions_are_counted_once(analyze):
    profile = analyze("Missions de 2021-01 à 2023-01 et de 2022-07 à 2023-07.")
    assert profile.experience_months == 30
    assert profile.experience_years == 2.5


@pytest.mark.parametrize(
    ("dates", "months"),
    [
        ("Jan 2020 - Mar 2021", 14),
        ("janvier 2020 à mars 2021", 14),
        ("févr. 2020 – août 2020", 6),
        ("01/2020 to 03/2021", 14),
        ("2020-01 - 2021-03", 14),
        ("15/01/2020 - 28/03/2021", 14),
        ("01/15/2020 - 03/28/2021", 14),
        ("2019 - 2021", 24),
        ("June 2026 to Present", 6),
        ("June 2026 to Current", 6),
        ("depuis juin 2026", 6),
        ("since June 2026", 6),
    ],
)
def test_date_formats(analyze, dates, months):
    assert analyze(f"Experience\nDeveloper, Acme, {dates}").experience_months == months


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Profil en cours de rédaction.",
        "Trois ans de Python",
        "5 years of Python experience",
        "Education\nBachelor of Science, 2015 - 2019",
        "Company Acme, call 2019 or 2020",
    ],
)
def test_unknown_duration_stays_unknown(analyze, text):
    profile = analyze(text)
    assert profile.experience_years is None
    assert profile.experience_status is ExperienceStatus.UNKNOWN


@pytest.mark.parametrize("dates", ["2021 - 2019", "Jan 2025 - Jan 2030", "2019 - 2019"])
def test_unreliable_dates_are_uncertain(analyze, dates):
    profile = analyze(f"Experience\nEngineer {dates}")
    assert profile.experience_years is None
    assert profile.experience_status is ExperienceStatus.UNCERTAIN
    assert len(profile.periods) == 1  # la preuve est conservée


@pytest.mark.parametrize(
    ("source", "dates", "months"),
    [
        ("Resume.csv", "07/2013 to Current", 24),  # archive : « présent » n'est pas 2026
        ("Resume.csv", "01/2016 to 01/2017, Manager 01/2017 to Current", 12),  # le CV cite 2017 : il date d'au moins 2017
        ("nouveau_depot", "06/2026 to Current", 6),
        ("Resume.csv", "03/2018 to Current", None),  # emploi en cours, date du CV inconnue : pas « 0 an »
    ],
)
def test_present_is_read_at_the_date_of_the_resume(lexicon, source, dates, months):
    row = {"candidate_id": "x", "source_dataset": source, "resume_text": f"Experience\nEngineer {dates}"}
    assert analyze_candidate(row, lexicon, today=date(2026, 12, 1)).experience_months == months


def test_studies_and_internships_are_kept_apart(analyze):
    profile = analyze(
        "EXPÉRIENCE PROFESSIONNELLE\nDéveloppeur, Acme, janvier 2022 à janvier 2024\n"
        "Stagiaire data, Beta, mars 2021 à septembre 2021\n"
        "FORMATION\nMaster en informatique, 2019 - 2021"
    )
    assert [p.kind for p in profile.periods] == [PeriodKind.WORK, PeriodKind.INTERNSHIP, PeriodKind.EDUCATION]
    assert profile.experience_months == 24


def test_flattened_resume_does_not_count_studies(analyze):
    profile = analyze(
        "Summary Careful planner Experience Payroll Assistant Dec 2013 to Dec 2016 Fictional Works Testville "
        "Sorted invoices by colour. Education and Training Bachelor of Science : Marketing 2006 to 2010 University Name"
    )
    assert profile.experience_months == 36


def test_job_titles_do_not_open_a_section(analyze):
    profile = analyze("Special Education Teacher, employed 2018 - 2020")
    assert profile.experience_months == 24


def test_planned_training_does_not_open_the_education_section(analyze):
    profile = analyze("Formation Docker prévue. Depuis juin 2024, développeur dans une entreprise.")
    assert profile.experience_months == 30


def test_section_title_after_a_sentence(analyze):
    assert analyze("Bon niveau en SQL. Expérience\nDéveloppeur web, mars 2021 – septembre 2023").experience_months == 30
