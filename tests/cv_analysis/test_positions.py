from src.cv_analysis.lexicon import Lexicon
from src.cv_analysis.service import analyze_cv
from tests.cv_analysis.conftest import REFERENCE

OCCUPATIONS = Lexicon.from_rows(
    [
        {"occupation_id": "occ-dev", "preferred_label": "software developer", "alternative_labels": "developer"},
        {"occupation_id": "occ-hr", "preferred_label": "human resources manager", "alternative_labels": "HR manager"},
        {"occupation_id": "occ-host", "preferred_label": "host", "alternative_labels": None},
    ],
    id_column="occupation_id",
)


def test_position_is_tied_to_a_dated_period(lexicon):
    text = (
        "Friendly host of events.\nExperience\nSoftware Developer, Acme, Jan 2020 - Jan 2021\n"
        "HR manager 2015 - 2018\nEducation\nBachelor of Science, developer track, 2010 - 2014"
    )
    positions = analyze_cv(text, "x", lexicon, REFERENCE, OCCUPATIONS).positions
    assert [(p.label, p.occupation_id, text[slice(*p.period)]) for p in positions] == [
        ("Software Developer", "occ-dev", "Jan 2020 - Jan 2021"),
        ("HR manager", "occ-hr", "2015 - 2018"),
    ]
    assert all(text[slice(*p.span)] == p.label for p in positions)


def test_positions_are_optional(lexicon):
    assert analyze_cv("Experience\nDeveloper 2019 - 2020", "x", lexicon, REFERENCE).positions == ()


def test_a_title_from_another_sentence_is_not_a_position(lexicon):
    """« Avec la RH » puis une date : la personne n'a pas été RH. Idem pour un mot coupé à 80 caractères."""
    colleague = "Experience\nWorked daily with the HR manager. Company Name May 2012 to May 2014 Fictional Role"
    assert analyze_cv(colleague, "x", lexicon, REFERENCE, OCCUPATIONS).positions == ()
    cut = "Experience\nMay 2012 to May 2014 " + "a " * 37 + " hosting events"
    assert cut[cut.index("2014") + 4 :][:80].endswith("host")
    assert analyze_cv(cut, "x", lexicon, REFERENCE, OCCUPATIONS).positions == ()
