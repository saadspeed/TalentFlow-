"""L'outil de mesure humaine : un corrigé faux donnerait un score faux sans prévenir."""

from datetime import date

import pytest

from src.cv_analysis import annotation as tool

TODAY = date(2026, 12, 1)
TEXT = "😀 Skills\nPython, SQL Server, Docker\nExperience\nDeveloper Jan 2020 - Dec 2021\nEducation\nBachelor of Science"


def _u16(expression):
    start = TEXT.index(expression)
    return [tool._utf16(TEXT, start), tool._utf16(TEXT, start + len(expression))]


def _annotated(skills, **changes):
    cv = {"id": "c1", "skills": [_u16(s) for s in skills], "degrees": [_u16("Bachelor of Science")]}
    return {"lot": "reglage", "cvs": [{**cv, "years": 2.0, "years_unknown": False, "done": True, **changes}]}


@pytest.fixture
def rows():
    return {"c1": {"candidate_id": "c1", "source_dataset": "test", "resume_text": TEXT}}


def test_perfect_annotations_give_a_perfect_score(rows, lexicon):
    result, details = tool.score(rows, _annotated(["Python", "SQL Server", "Docker"]), lexicon, TODAY)
    assert result["competences_exact"]["f1"]["valeur"] == result["diplomes"]["f1"]["valeur"] == 1
    assert result["duree"]["a_un_an_pres"] == 1
    assert details == [{"id": "c1", "en_trop": [], "oubliees": []}]


def test_errors_are_counted_on_the_right_side(rows, lexicon):
    # L'humain a marqué « Server » seul et « Skills », et n'a pas marqué Docker.
    result, details = tool.score(rows, _annotated(["Python", "Server", "Skills"]), lexicon, TODAY)
    loose, exact = result["competences_souple"], result["competences_exact"]
    assert (loose["precision"]["valeur"], loose["rappel"]["valeur"]) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert exact["precision"]["valeur"] == pytest.approx(1 / 3)
    assert details == [{"id": "c1", "en_trop": ["docker"], "oubliees": ["skills"]}]


def test_unfinished_resumes_are_ignored_and_unknown_durations_checked(rows, lexicon):
    annotations = _annotated(["Python"], years=None, years_unknown=True)
    annotations["cvs"].append({**annotations["cvs"][0], "done": False})
    result, _ = tool.score(rows, annotations, lexicon, TODAY)
    assert result["cv_annotes"] == 1 and result["duree"]["inventees"] == 1 and result["duree"]["comparees"] == 0


def test_passage_is_stable_and_cut_between_words():
    text = "competence " * 1000
    start, end = tool.passage("cand_1", text)
    assert (start, end) == tool.passage("cand_1", text) and tool.PASSAGE <= end - start < tool.PASSAGE + 30
    assert text[start:end].startswith("competence") and text[start:end].endswith("competence")
    assert tool.passage("cand_1", "court") == (0, 5)


def test_page_is_offline_and_resume_text_cannot_run_code(rows, lexicon):
    rows["c1"]["resume_text"] = "</script><script>alert(1)</script>"
    page = tool.build_page(rows.values(), "reglage", lexicon, TODAY)
    assert "alert(1)</script>" not in page and "default-src 'none'" in page
    assert "http://" not in page and "https://" not in page
