from src.cv_analysis.lexicon import Lexicon, load_extra_terms
from src.cv_analysis.service import analyze_cv, public_analysis
from tests.cv_analysis.conftest import REFERENCE


def row(skill_id, label, aliases=None):
    return {"skill_id": skill_id, "preferred_label": label, "alternative_labels": aliases}


def test_official_label_wins_over_the_alias_of_another_concept():
    lexicon = Lexicon.from_rows([row("a", "SQL"), row("b", "databases", "SQL | DB")])
    assert lexicon.entries["sql"].ids == ("a",)
    assert lexicon.entries["db"].ids == ("b",)


def test_esco_wins_over_extra_terms_and_no_id_is_invented():
    lexicon = Lexicon.from_rows([row("a", "SQL")], [("SQL",), ("Docker",)])
    assert lexicon.entries["sql"].ids == ("a",)
    assert lexicon.entries["docker"].ids == ()


def test_blank_aliases_and_incomplete_rows_are_ignored():
    lexicon = Lexicon.from_rows([row("a", "SQL", " | |  "), row("", "ghost"), row("b", None), row("c", "2020")])
    assert set(lexicon.entries) == {"sql"}


def test_ordinary_words_listed_by_esco_are_not_skills():
    """Cas réels d'ESCO v1.2.0, trouvés en analysant 3 039 textes professionnels."""
    lexicon = Lexicon.from_rows(
        [
            row("airport", "compile airport certification manuals", "equipment | and procedures"),
            row("creative", "think creatively", "design"),
            row("computing", "computer technology", "IT"),
            row("chain", "blockchain consensus mechanisms", "POS"),
            row("schedule", "plan"),
        ]
    )
    noise = "Did it plan the design and procedures of the equipment? Cashier, POS."
    assert lexicon.find(noise) == []
    assert [entry.surface for _, entry in lexicon.find("IT support")] == ["IT"]


def test_spellings_of_one_tool_share_the_esco_concept():
    lexicon = Lexicon.from_rows([row("ps", "Adobe Photoshop")], [("Photoshop", "Adobe Photoshop"), ("K8s", "Kubernetes")])
    assert lexicon.entries["photoshop"].ids == ("ps",)
    assert lexicon.entries["adobe photoshop"].name == "Photoshop"
    assert lexicon.entries["kubernetes"].ids == ()


def test_examples_of_a_concept_stay_distinct_skills():
    """ESCO range Ada et Lua sous le même concept : la fiche doit montrer les deux."""
    profile = analyze_cv("x", "Ada, Lua", Lexicon.from_rows([row("prog", "computer programming", "Ada | Lua")]), REFERENCE)
    assert public_analysis(profile)["skills"] == ["Ada", "Lua"]
    assert public_analysis(profile)["esco_normalized_skills"] == ["computer programming"]


def test_false_friends_found_in_the_real_resumes():
    lexicon = Lexicon.from_rows(
        [row("conf", "Chef (tools for software configuration management)"), row("vr", "augmented reality", "AR"),
         row("prog", "computer programming", "Ada"), row("sap", "SAP Data Services", "SAP")],
        [("Spring", "Spring Framework"), ("REST API", "REST"), ("SAP",), ("Java",)],
    )  # fmt: skip

    def skills(text):
        return public_analysis(analyze_cv("x", text, lexicon, REFERENCE))["skills"]

    assert skills("Executive Chef, AP/AR, ADA and FMLA, the rest of the team, class of Spring 2014") == []
    assert skills("Java, Spring, REST") == ["Java", "Spring", "REST API"]
    assert skills("Built REST services") == ["REST API"]
    assert lexicon.entries["sap"].ids == ()  # reconnu, mais pas relié au mauvais produit


def test_plural_and_singular_are_shown_once():
    lexicon = Lexicon.from_rows([row("pol", "company policies", "company policy | corporate rules")])
    assert lexicon.entries["company policy"].name == "company policies"
    assert lexicon.entries["corporate rules"].name == "corporate rules"


def test_general_words_count_only_in_a_skills_section():
    lexicon = Lexicon.from_rows([], [("~ Sales", "Selling"), ("Python",)])
    profile = analyze_cv("x", "Increased sales by 20%.\nSkills\nSelling, Python", lexicon, REFERENCE)
    assert public_analysis(profile)["skills"] == ["Sales", "Python"]


def test_version_changes_with_content_only():
    rows = [row("a", "SQL"), row("b", "Python (computer programming)")]
    assert Lexicon.from_rows(rows).version == Lexicon.from_rows(rows[::-1]).version
    assert Lexicon.from_rows(rows).version != Lexicon.from_rows(rows, [("Docker",)]).version


def test_shipped_terms_are_readable():
    terms = load_extra_terms()
    assert ("Docker",) in terms
    surfaces = [s.casefold().lstrip("~ ") for names in terms for s in names]
    assert len(surfaces) == len(set(surfaces)), "terme en double dans extra_terms.txt"


def test_version_changes_with_any_visible_change():
    def version(*terms):
        return Lexicon.from_rows([], terms).version

    assert version(("Docker",)) == version(("Docker",))
    assert len({version(("Docker",)), version(("~Docker",)), version(("Docker", "docker engine")), version(("Podman", "Docker"))}) == 4
