"""Mesurer la qualité sur de vrais CV : un humain annote, sans voir le résultat du module.

    python -m src.cv_analysis.annotation page lots.json --lot reglage     # crée la page à remplir
    python -m src.cv_analysis.annotation score lots.json annotations.json # calcule les mesures

La page est un fichier local sans aucun accès réseau. Elle contient de vrais CV : elle et les
annotations restent hors de Git. ``score`` n'affiche que des chiffres agrégés.

Compétences : l'humain marque celles d'un passage tiré au hasard, et seules les réponses du
module situées dans ce passage sont comparées. Diplômes et durée portent sur le CV entier.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import zlib
from collections.abc import Iterable
from datetime import date
from pathlib import Path

from src.cv_analysis.domain import CvProfile, Span, Status
from src.cv_analysis.export import DATA, _read
from src.cv_analysis.lexicon import Lexicon, load_extra_terms
from src.cv_analysis.service import analyze_candidate

TEMPLATE = Path(__file__).with_name("annotation.html")
PASSAGE = 1500
_DRAWS = 2000

Pair = tuple[int, int, int, int]  # réponses justes, réponses données, attendus retrouvés, attendus


def passage(candidate_id: str, text: str) -> Span:
    """Un passage par CV, toujours le même pour un identifiant donné, coupé entre deux mots."""
    if len(text) <= PASSAGE * 1.2:
        return 0, len(text)
    start = random.Random(zlib.crc32(candidate_id.encode())).randrange(len(text) - PASSAGE)
    end = start + PASSAGE
    while start and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    return start, end


def _utf16(text: str, position: int) -> int:
    return len(text[:position].encode("utf-16-le")) // 2


def _codepoint(text: str, position: int) -> int:
    """Le navigateur compte en UTF-16 : un emoji y vaut deux positions."""
    return len(text.encode("utf-16-le")[: 2 * position].decode("utf-16-le", "ignore"))


def build_page(rows: Iterable[dict], lot: str, lexicon: Lexicon, today: date) -> str:
    items = []
    for row in rows:
        text = row["resume_text"]
        start, end = passage(row["candidate_id"], text)
        reference = analyze_candidate(row, lexicon, today).reference_month
        items.append({"id": row["candidate_id"], "text": text, "from": _utf16(text, start), "to": _utf16(text, end), "present": reference})
    data = json.dumps({"lot": lot, "items": items}, ensure_ascii=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", data)


def compare(expected: dict[str, list[Span]], found: dict[str, list[Span]], exact: bool) -> Pair:
    """Compare deux ensembles d'expressions, chacune avec toutes ses positions.

    Souple : les expressions se chevauchent (« SQL » dans « SQL Server »). Exact : mêmes bornes.
    """

    def same(a: Span, b: Span) -> bool:
        return a == b if exact else a[0] < b[1] and b[0] < a[1]

    def matched(ones: list[Span], others: dict[str, list[Span]]) -> bool:
        return any(same(a, b) for a in ones for spans in others.values() for b in spans)

    return (
        sum(matched(spans, expected) for spans in found.values()),
        len(found),
        sum(matched(spans, found) for spans in expected.values()),
        len(expected),
    )


def ratios(pairs: Iterable[Pair]) -> tuple[float, float, float]:
    """Précision, rappel et F1 sur l'ensemble des CV."""
    right, given, recalled, wanted = (sum(column) for column in zip(*pairs))
    precision, recall = right / given if given else 0.0, recalled / wanted if wanted else 0.0
    return precision, recall, 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def interval(pairs: list[Pair]) -> list[tuple[float, float]]:
    """Intervalle à 95 % : on retire des CV au hasard, avec remise, et on recalcule."""
    rng = random.Random(0)
    draws = [ratios(rng.choices(pairs, k=len(pairs))) for _ in range(_DRAWS)]
    return [(sorted(c)[int(0.025 * _DRAWS)], sorted(c)[int(0.975 * _DRAWS)]) for c in zip(*draws)]


def _group(text: str, spans: Iterable[Span]) -> dict[str, list[Span]]:
    groups: dict[str, list[Span]] = {}
    for span in spans:
        groups.setdefault(" ".join(text[slice(*span)].split()).casefold(), []).append(span)
    return groups


def found_skills(profile: CvProfile, window: Span) -> dict[str, list[Span]]:
    groups: dict[str, list[Span]] = {}
    for fact in profile.facts:
        if fact.status is Status.ACCEPTED and window[0] <= fact.span[0] and fact.span[1] <= window[1]:
            groups.setdefault(fact.name.casefold(), []).append(fact.span)
    return groups


def score(rows: dict[str, dict], annotations: dict, lexicon: Lexicon, today: date) -> tuple[dict, list[dict]]:
    """Mesures agrégées, puis détail des écarts (privé, réservé au lot de réglage)."""
    loose, exact, degrees, gaps, details = [], [], [], [], []
    invented = missing = 0
    done = [cv for cv in annotations["cvs"] if cv["done"]]
    for cv in done:
        row = rows[cv["id"]]
        text, profile = row["resume_text"], analyze_candidate(row, lexicon, today)

        def spans(kind: str, text: str = text, cv: dict = cv) -> list[Span]:
            return [(_codepoint(text, a), _codepoint(text, b)) for a, b in cv[kind]]

        expected, found = _group(text, spans("skills")), found_skills(profile, passage(cv["id"], text))
        loose.append(compare(expected, found, exact=False))
        exact.append(compare(expected, found, exact=True))
        degrees.append(compare(
            {str(s): [s] for s in spans("degrees")}, {str(f.span): [f.span] for f in profile.education}, exact=False,
        ))  # fmt: skip
        if cv["years"] is not None:
            if profile.experience_years is None:
                missing += 1
            else:
                gaps.append(abs(profile.experience_years - cv["years"]))
        elif cv["years_unknown"]:
            invented += profile.experience_years is not None
        details.append({
            "id": cv["id"],
            "en_trop": [n for n, s in found.items() if not compare(expected, {n: s}, False)[0]],
            "oubliees": [n for n, s in expected.items() if not compare({n: s}, found, False)[2]],
        })  # fmt: skip

    def summary(pairs: list[Pair]) -> dict:
        names = ("precision", "rappel", "f1")
        return dict(zip(names, ({"valeur": v, "ic95": i} for v, i in zip(ratios(pairs), interval(pairs)))))

    return {
        "lot": annotations["lot"],
        "cv_annotes": len(done),
        "competences_attendues": sum(p[3] for p in loose),
        "competences_souple": summary(loose),
        "competences_exact": summary(exact),
        "diplomes": summary(degrees),
        "duree": {
            "comparees": len(gaps),
            "ecart_median_annees": statistics.median(gaps) if gaps else None,
            "a_un_an_pres": sum(g <= 1 for g in gaps) / len(gaps) if gaps else None,
            "non_repondues": missing,
            "inventees": invented,
        },
        "analysis_version": f"{analyze_candidate({'candidate_id': '', 'resume_text': ''}, lexicon, today).version}+{lexicon.version}",
    }, details


def agreement(rows: dict[str, dict], first: dict, second: dict) -> tuple[int, tuple[float, float, float]]:
    """Accord entre deux humains : le plafond réaliste de toute mesure du module."""
    others = {cv["id"]: cv for cv in second["cvs"] if cv["done"]}
    pairs = []
    for cv in first["cvs"]:
        if cv["done"] and cv["id"] in others:
            text = rows[cv["id"]]["resume_text"]
            a, b = (_group(text, [(_codepoint(text, x), _codepoint(text, y)) for x, y in c["skills"]]) for c in (cv, others[cv["id"]]))
            pairs.append(compare(a, b, exact=False))
    return len(pairs), ratios(pairs) if pairs else (0.0, 0.0, 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("page", "score"))
    parser.add_argument("lots", type=Path, help='{"reglage": [identifiants], "test": [identifiants]}')
    parser.add_argument("annotations", type=Path, nargs="?", help="fichier téléchargé depuis la page")
    parser.add_argument("--lot", default="reglage")
    parser.add_argument("--second", type=Path, help="annotations d'une autre personne, pour mesurer l'accord")
    parser.add_argument("--details", action="store_true", help="écrit les écarts à côté des annotations (lot de réglage)")
    args = parser.parse_args()

    rows = {row["candidate_id"]: row for row in _read(DATA / "resumes" / "resumes_clean.csv")}
    lexicon = Lexicon.from_rows(_read(DATA / "skills" / "esco_skills_clean.csv"), load_extra_terms())
    if args.action == "page":
        ids = json.loads(args.lots.read_text(encoding="utf-8"))[args.lot]
        output = args.lots.with_name(f"annoter_{args.lot}.html")
        output.write_text(build_page([rows[i] for i in ids], args.lot, lexicon, date.today()), encoding="utf-8")
        print(f"{len(ids)} CV à annoter : {output}")
        return
    if not args.annotations:
        parser.error("indiquer le fichier d'annotations")
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    if args.details and annotations["lot"] != "reglage":
        parser.error("les écarts du lot de test ne se regardent pas : le module serait réglé sur son examen")
    if not any(cv["done"] for cv in annotations["cvs"]):
        parser.error("aucun CV n'est marqué « terminé » dans ce fichier")
    measures, details = score(rows, annotations, lexicon, date.today())
    print(json.dumps(measures, ensure_ascii=False, indent=1))
    if args.second:
        count, (_, _, f1) = agreement(rows, annotations, json.loads(args.second.read_text(encoding="utf-8")))
        print(f"Accord entre les deux annotateurs sur {count} CV : F1 {f1:.1%}")
    if args.details:
        output = args.annotations.with_name("ecarts_reglage.json")
        output.write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Écarts détaillés, privés : {output}")


if __name__ == "__main__":
    main()
