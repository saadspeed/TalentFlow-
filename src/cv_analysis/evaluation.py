"""Mesure de l'analyse de CV contre un corrigé humain, et comparaison des variantes.

    python -m src.cv_analysis.evaluation corrige.jsonl --skills data/processed/skills/esco_skills_clean.csv

Une ligne du corrigé = un CV : ``id, lang, domain, text, skills, experience_months, education``.
``skills`` liste la première graphie de chaque compétence attestée ; ``esco`` (facultatif)
associe cette graphie à l'identifiant ESCO attendu, ou ``null`` s'il n'existe pas.

La sortie ne contient que des chiffres agrégés : elle peut être transmise à C5 (MLflow).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from src.cv_analysis.domain import CvProfile, SkillFact, Status
from src.cv_analysis.lexicon import Lexicon, load_extra_terms
from src.cv_analysis.service import analyze_cv


@dataclass
class Counts:
    """Vrais positifs, faux positifs, oublis."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, expected: set, found: set) -> None:
        self.tp += len(expected & found)
        self.fp += len(found - expected)
        self.fn += len(expected - found)

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    @property
    def f1(self) -> float | None:
        total = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / total if total else None


def _accepted(profile: CvProfile) -> list[SkillFact]:
    return list(profile.skills_with(Status.ACCEPTED))


def _every_mention(profile: CvProfile) -> list[SkillFact]:
    """Ignore le contexte : sert à mesurer l'apport des règles de négation."""
    unique: dict[str, SkillFact] = {}
    for fact in profile.facts:
        unique.setdefault(fact.name.casefold(), fact)
    return list(unique.values())


def build_variants(rows: list[dict]) -> dict[str, tuple[Lexicon, Callable[[CvProfile], list[SkillFact]]]]:
    """Du plus simple au complet : chaque ligne ajoute une seule idée."""
    labels_only = [{**row, "alternative_labels": None} for row in rows]
    full = Lexicon.from_rows(rows, load_extra_terms())
    return {
        "A · libellés ESCO": (Lexicon.from_rows(labels_only), _every_mention),
        "A+ · avec alias ESCO": (Lexicon.from_rows(rows), _every_mention),
        "B- · avec termes complémentaires": (full, _every_mention),
        "B · avec contexte (retenue)": (full, _accepted),
    }


def evaluate(gold: list[dict], lexicon: Lexicon, select: Callable[[CvProfile], list[SkillFact]], reference: date) -> dict:
    skills, links = Counts(), Counts()
    groups: dict[str, Counts] = defaultdict(Counts)
    education, wrong_status = Counts(), 0
    errors_months, known, answered, invented = [], 0, 0, 0
    latencies = []

    for cv in gold:
        start = time.perf_counter()
        profile = analyze_cv(cv["id"], cv["text"], lexicon, reference)
        latencies.append((time.perf_counter() - start) * 1000)

        found = select(profile)
        names = {fact.label.casefold() for fact in found}
        expected = {label.casefold() for label in cv["skills"]}
        skills.add(expected, names)
        groups[cv["domain"]].add(expected, names)
        if "esco" in cv:
            links.add({i for i in cv["esco"].values() if i}, {f.skill_id for f in found if f.skill_id})

        months = cv["experience_months"]
        if months is None:
            invented += profile.experience_months is not None
        else:
            known += 1
            if profile.experience_months is not None:
                answered += 1
                errors_months.append(abs(profile.experience_months - months))

        # Un diplôme est retrouvé si son libellé contient celui du corrigé.
        left = list(profile.education)
        for label, status in cv["education"]:
            match = next((f for f in left if f.label.casefold().startswith(label.casefold())), None)
            if match is None:
                education.fn += 1
                continue
            left.remove(match)
            education.tp += 1
            wrong_status += match.status.value != status
        education.fp += len(left)

    macro = [c.f1 for c in groups.values() if c.f1 is not None]
    latencies.sort()
    return {
        "cv": len(gold),
        "skills": {"tp": skills.tp, "fp": skills.fp, "fn": skills.fn, "precision": skills.precision,
                   "recall": skills.recall, "f1_micro": skills.f1,
                   "f1_macro": statistics.mean(macro) if macro else None},
        "esco": {"tp": links.tp, "fp": links.fp, "fn": links.fn, "precision": links.precision,
                 "recall": links.recall, "f1": links.f1},
        "experience": {"known": known, "answered": answered,
                       "mae_months": statistics.mean(errors_months) if errors_months else None,
                       "invented": invented},
        "education": {"tp": education.tp, "fp": education.fp, "fn": education.fn, "f1": education.f1,
                      "wrong_status": wrong_status},
        "latency_ms": {"p50": statistics.median(latencies), "p95": latencies[int(0.95 * (len(latencies) - 1))]},
    }  # fmt: skip


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _cell(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gold", type=Path)
    parser.add_argument("--skills", type=Path, required=True, help="CSV ESCO de l'équipe")
    parser.add_argument("--reference", type=date.fromisoformat, default=date.today())
    parser.add_argument("--json", type=Path, help="fichier où écrire les mesures agrégées")
    args = parser.parse_args()

    csv.field_size_limit(10_000_000)
    with args.skills.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    gold = read_jsonl(args.gold)

    results = {}
    print("| Variante | VP / FP / FN | Précision | Rappel | F1 micro | F1 macro | F1 ESCO | p95 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, (lexicon, select) in build_variants(rows).items():
        r = results[name] = {**evaluate(gold, lexicon, select, args.reference), "lexicon_version": lexicon.version}
        s = r["skills"]
        print(f"| {name} | {s['tp']} / {s['fp']} / {s['fn']} | {_cell(s['precision'])} | {_cell(s['recall'])} "
              f"| {_cell(s['f1_micro'])} | {_cell(s['f1_macro'])} | {_cell(r['esco']['f1'])} | {r['latency_ms']['p95']:.1f} ms |")
    print("\nExpérience :", r["experience"], "\nFormation :", r["education"])
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
