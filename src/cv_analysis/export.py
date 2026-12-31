"""Profils structurés de tous les CV, pour la recherche (C2) et le matching (C4).

    python -m src.cv_analysis.export

Lit ``data/processed/`` et écrit ``data/processed/resumes/candidates_enriched.json``, le fichier
attendu par ``docs/search/INTEGRATION.md`` (C2). Aucun texte de CV n'y figure. À relancer après
chaque changement de données ou d'``ANALYSIS_VERSION``, et après un ``dvc repro``, qui vide ce dossier.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator, Mapping
from datetime import date
from pathlib import Path
from typing import Any

from src.cv_analysis.domain import CvProfile, Status
from src.cv_analysis.lexicon import DATA, Lexicon, load_lexicons, read_csv
from src.cv_analysis.service import analyze_candidate, public_analysis


def search_profile(profile: CvProfile) -> dict[str, Any]:
    """Un candidat au format de C2. ``years_experience`` est le nom de C2 pour ``experience_years``."""
    public = public_analysis(profile)
    accepted = profile.skills_with(Status.ACCEPTED)
    titles = {position.label.casefold(): position.label for position in reversed(profile.positions)}
    return {
        "candidate_id": public["candidate_id"],
        "skills": public["skills"],
        "years_experience": public["experience_years"],
        "experience_is_estimated": public["experience_is_estimated"],
        "experience_reference_date": public["experience_reference_date"],
        "internships": public["internships"],
        "education": public["education"],
        "job_titles": list(titles.values())[::-1],
        "esco_skill_ids": list(dict.fromkeys(fact.skill_id for fact in accepted if fact.skill_id)),
        "skill_details": [{"name": f.name, "skill_id": f.skill_id, "esco_label": f.esco_label} for f in accepted],
        "analysis_version": f"{profile.version}+{profile.lexicon_version}",
    }


def export_profiles(
    candidates: Iterable[Mapping[str, Any]], lexicon: Lexicon, occupations: Lexicon, today: date
) -> Iterator[dict[str, Any]]:
    for row in candidates:
        yield search_profile(analyze_candidate(row, lexicon, today, occupations))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA, help="dossier data/processed")
    parser.add_argument("--output", type=Path, help="par défaut : <data>/resumes/candidates_enriched.json")
    args = parser.parse_args()
    output = args.output or args.data / "resumes" / "candidates_enriched.json"

    lexicon, occupations = load_lexicons(args.data)
    profiles = list(export_profiles(read_csv(args.data / "resumes" / "resumes_clean.csv"), lexicon, occupations, date.today()))

    partial = output.with_suffix(".tmp")  # C2 ne lit jamais un fichier à moitié écrit
    partial.write_text(json.dumps(profiles, ensure_ascii=False, indent=1), encoding="utf-8")
    partial.replace(output)
    known = sum(profile["years_experience"] is not None for profile in profiles)
    print(f"{len(profiles)} profils, {known} durées connues, version {profiles[0]['analysis_version'] if profiles else '-'}\n{output}")


if __name__ == "__main__":
    main()
