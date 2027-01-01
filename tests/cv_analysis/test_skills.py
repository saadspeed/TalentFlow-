"""Compétences : ponctuation, ambiguïté, négation, intention, preuves."""

import time

import pytest

from src.cv_analysis.domain import Status


def names(profile, status=Status.ACCEPTED):
    return [fact.name for fact in profile.skills_with(status)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("C++, C#, .NET, Node.js", ["C++", "C#", ".NET", "Node.js"]),
        ("C#/.NET;C++/C#|Node.js/Python.", ["C#", ".NET", "C++", "Node.js", "Python"]),
        ("(Python) [SQL] •Docker -AWS", ["Python", "SQL", "Docker", "AWS"]),
        ("Skills:Python,SQL", ["Python", "SQL"]),
        ("JavaScript et PostgreSQL", ["JavaScript", "PostgreSQL"]),  # ni Java, ni SQL
        ("Python, python, PYTHON", ["Python"]),
        ("SQL Server 2019", ["SQL Server"]),  # l'expression longue gagne
        ("SQL and SQL Server", ["SQL", "SQL Server"]),  # deux outils réellement cités
        ("K8s puis Kubernetes", ["Kubernetes"]),
    ],
)
def test_mentions(analyze, text, expected):
    assert names(analyze(text)) == expected


@pytest.mark.parametrize(
    ("text", "accepted", "negated"),
    [
        ("Python, SQL. Aucune expérience Docker.", ["Python", "SQL"], ["Docker"]),
        ("Not familiar with AWS, strong SQL", ["SQL"], ["AWS"]),
        ("No experience with Docker, Kubernetes or AWS. Python daily.", ["Python"], ["Docker", "Kubernetes", "AWS"]),
        ("Pas de connaissance de Docker ni de Kubernetes, Python avancé", ["Python"], ["Docker", "Kubernetes"]),
        ("Je n'ai jamais utilisé Docker mais je maîtrise Python", ["Python"], ["Docker"]),
        ("No experience with Docker and strong SQL", ["SQL"], ["Docker"]),
        ("Docker : aucune expérience, SQL", ["SQL"], ["Docker"]),
        ("Never used Docker\nPython", ["Python"], ["Docker"]),
        ("not only Python but also SQL", ["Python", "SQL"], []),
        ("sans oublier Docker", ["Docker"], []),
        ("Kubernetes, no Docker.", ["Kubernetes"], ["Docker"]),
        # Phrases de vrais CV : aucune n'est une négation de la compétence.
        ("Eligible to work with no restriction Skills Python, SQL", ["Python", "SQL"], []),
        ("LinkedIn, No Expiry Technical Skills Python, SQL", ["Python", "SQL"], []),
        ("Helping customers who don't know Python", ["Python"], []),
        ("No experience required, Python", ["Python"], []),
        ("Without supervision, delivered Python tools", ["Python"], []),
    ],
)
def test_negation_scope(analyze, text, accepted, negated):
    profile = analyze(text)
    assert names(profile) == accepted
    assert names(profile, Status.NEGATED) == negated


@pytest.mark.parametrize(
    "text",
    ["Formation Docker prévue", "I want to learn Docker", "Souhaite apprendre Docker", "Currently learning Docker"],
)
def test_intention_is_not_a_skill(analyze, text):
    profile = analyze(text)
    assert names(profile) == []
    assert names(profile, Status.PLANNED) == ["Docker"]


def test_a_course_schedule_is_not_an_intention(analyze):
    text = "Populated the course schedule from another system and developed a Python console application for Scheduled jobs"
    assert names(analyze(text)) == ["Python"]


@pytest.mark.parametrize(
    ("text", "accepted"),
    [
        ("I go to meetings", []),
        ("Go to meetings with SQL", ["SQL"]),
        ("R. Smith, R & D manager", []),
        ("Programming languages: Go, Rust, R", ["Go", "Rust", "R"]),
        ("Python, R, SQL", ["Python", "R", "SQL"]),
        ("Advanced MS Excel", ["Excel"]),
        ("I excel at teamwork", []),
        ("Skill Details\nR- Exprience - 12 months", ["R"]),
    ],
)
def test_common_words_need_a_technical_context(analyze, text, accepted):
    assert names(analyze(text)) == accepted


def test_every_fact_points_to_its_proof(analyze):
    text = "Été 2020 : café, naïveté…\n\nPython   et\tSQL ; pas d'expérience Docker"
    facts = analyze(text).facts
    assert len(facts) == 3
    for fact in facts:
        assert text[slice(*fact.span)] == fact.label


def test_contradiction_keeps_both_proofs(analyze):
    profile = analyze("Docker, Python. No experience with Docker.")
    assert names(profile) == ["Docker", "Python"]
    assert names(profile, Status.NEGATED) == ["Docker"]


def test_alias_and_official_label_share_one_id(analyze):
    ids = {f.skill_id for f in analyze("Structured Query Language. SQL. Python3. Python").facts}
    assert ids == {"test-sql", "test-py"}


def test_ambiguous_alias_is_kept_without_id(analyze):
    (fact,) = analyze("Project management").facts
    assert fact.status is Status.ACCEPTED
    assert fact.skill_id is None
    assert fact.candidates == ("test-pm", "test-pm2")


@pytest.mark.parametrize("text", ["Python " * 7000, "no experience with Docker, " * 2000])
def test_long_text_without_sentences_stays_fast(analyze, text):
    """Garde-fou : ces textes prenaient 7 s avant de borner la fenêtre de contexte."""
    start = time.perf_counter()
    analyze(text)
    assert time.perf_counter() - start < 3
