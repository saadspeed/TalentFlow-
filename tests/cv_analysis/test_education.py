import pytest

from src.cv_analysis.service import public_analysis


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Master informatique en cours.", ["Master informatique en cours"]),
        ("Currently pursuing a Master of Science in Data Science at MIT", ["Master of Science in Data Science (en cours)"]),
        ("Licence en mathématiques, 2016 - 2019", ["Licence en mathématiques"]),
        ("Bachelor of Science : Marketing , 2010", ["Bachelor of Science: Marketing"]),
        ("MBA, Harvard. PhD in Physics, 2012", ["MBA", "PhD in Physics"]),
        ("Diplôme d'ingénieur en informatique, EMSI", ["Diplôme d'ingénieur en informatique"]),
        ("Education\nMaster, 2020\nBS, 2018", ["Master", "BS"]),
        ("High School Diploma", ["High School Diploma"]),
        ("Education High School Diploma 2005 Lincoln", ["High School Diploma"]),  # comptait double dans 334 vrais CV
    ],
)
def test_degrees(analyze, text, expected):
    assert public_analysis(analyze(text))["education"] == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Certified Scrum Master",
        "Webmaster, master data management, mastered SQL",
        "MS Office, MS Excel",
        "Education\nMS Office, MS Excel",
        "Valid driver's licence",
        "Bachelor's degree required",
        "Master's degree or equivalent",
        "Be a team player",
    ],
)
def test_not_a_degree(analyze, text):
    assert public_analysis(analyze(text))["education"] == []


def test_field_of_study_is_not_a_skill(analyze):
    result = public_analysis(analyze("Master of Science in Project Management. SQL"))
    assert result["skills"] == ["SQL"]
    assert result["education"] == ["Master of Science in Project Management"]


def test_subject_written_after_the_degree_is_not_a_skill(analyze):
    assert public_analysis(analyze("Education Bachelor of Arts , SQL 2010 City. Skills Python"))["skills"] == ["Python"]
