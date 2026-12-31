"""Lexique : quelles expressions chercher, et vers quel concept ESCO elles pointent.

Le lexique se construit une fois par processus, à partir des lignes de la table
``skills`` (ou du CSV du même format). Il ne fabrique aucun identifiant.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import spacy
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc
from spacy.util import compile_infix_regex, compile_prefix_regex, compile_suffix_regex, filter_spans

from src.cv_analysis.domain import Span

TERMS_FILE = Path(__file__).with_name("extra_terms.txt")
DATA = Path(__file__).resolve().parents[2] / "data" / "processed"

# « Python (computer programming) » : les CV écrivent « Python ».
_QUALIFIER = re.compile(r"\s*\([^()]*\)\s*$")
_TECH_TOKEN = re.compile(r"^(?:[A-Za-z]\+\+|[A-Za-z]#|\.NET)$", re.IGNORECASE)

# --- Règles issues de la relecture d'ESCO v1.2.0 et des 2 647 CV de l'équipe -----------

# Noms de produits qui sont aussi des mots courants : la bonne casse suffit en milieu de phrase.
PRODUCT_NAMES = frozenset(
    """adp agile apache cad citrix confluence erp excel flash gis keynote kronos lan maven oracle outlook rest sage scala slack
    solidity tableau wan windows word""".split()
)
# Mots courants, prénoms ou saisons : bonne casse ET contexte technique exigés (voir skills.py).
# « Spring 2014 » est le printemps, « ADA » une loi américaine, « Julia » souvent un prénom.
COMMON_WORDS = PRODUCT_NAMES | frozenset(
    """absorb access ada basic canvas ceylon cucumber curl dart dylan euphoria express fantom flask go hack harvest helm hive
    io julia less notion pascal pig polish puppet rails react rudder ruby rust salt sas scratch shiva smalltalk soap spark
    spring struts swift turing unity vagrant vite""".split()
)

# Les alias ESCO d'un seul mot minuscule sont ignorés : « equipment » y désigne des
# manuels d'aéroport, « design » la pensée créative. Exceptions relues une par une.
KEPT_ALIASES = frozenset(
    """bookkeeping counselling cybersecurity microbiology nephrology oncology orthodontia phlebotomy photovoltaics
    podiatry pulmonology tailoring telecommunication troubleshooting tutoring woodworking""".split()
)

# Expressions écartées car leur sens habituel dans un CV n'est pas celui d'ESCO.
REJECTED = frozenset(
    # verbes et noms trop généraux
    ["plan", "energy", "history", "hair", "dies", "logic", "sing", "email"]
    # SPARK est un cadre Java dans ESCO, pas Apache Spark ; Git y est une famille d'outils
    + ["spark", "git"]
    # vus dans les vrais CV : « Chef » cuisinier et non logiciel, « AR » comptes clients et non réalité
    # augmentée, « migration » de données et non de population, « logging » de journaux et non de bois
    + ["chef", "ar", "assembly", "source", "migration", "logging", "ct", "support staff"]
    # liens ESCO officiels mais trompeurs ; l'outil reste reconnu par extra_terms.txt, sans identifiant
    + ["sap", ".net", "visual studio .net", "visual studio", "peoplesoft", "saas", "direct marketing", "data collection"]
    + ["medical equipment", "financial data", "state regulations", "identify opportunities", "creative solutions", "managing projects"]
    + ["managing project", "software as a service", "big data", "gps", "process design", "set goals", "training plan"]
    + ["financial control", "product requirements", "job opportunities", "yahoo"]
    # sigles : POS = caisse et non blockchain, EMS = secours, NOC = supervision réseau...
    + "pos pow cpt stl dmp dmt rs sai st ems cmm spe mpt sbr aoi nec rt re ste sne noc tec toc ict ic ng os".split()
)

_SHORT_ACRONYM = 4
_DANGLING = re.compile(r"^(?:and|or|of|with)\s|\s(?:and|or|of|the|with)$", re.IGNORECASE)


@dataclass(frozen=True)
class Entry:
    surface: str  # expression cherchée, casse d'origine
    name: str  # graphie à afficher : « Kubernetes » pour « K8s »
    method: str  # exact | alias | term
    ids: tuple[str, ...]  # plusieurs identifiants = alias ambigu
    needs_context: bool = False
    strict: bool = False  # la majuscule seule ne prouve rien : « Spring », « Go »
    exact_case: bool = False  # « IT » n'est pas « it »
    skills_only: bool = False  # mot général, retenu seulement dans une rubrique Compétences


def _build_tokenizer(nlp: spacy.language.Language) -> None:
    """Adapte le découpage anglais de spaCy aux CV techniques.

    Par défaut, spaCy coupe « C# » en deux et garde « C#/.NET » en un seul bloc.
    """
    defaults = nlp.Defaults
    nlp.tokenizer.token_match = _TECH_TOKEN.match
    nlp.tokenizer.prefix_search = compile_prefix_regex([*defaults.prefixes, "•", "●", "▪", r"[-/|](?=\w)"]).search
    nlp.tokenizer.suffix_search = compile_suffix_regex([*defaults.suffixes, r"(?<=[+#\w])\.", r"[/|:-]"]).search
    nlp.tokenizer.infix_finditer = compile_infix_regex([*defaults.infixes, r"[/;|,:()\[\]•●▪*&]"]).finditer


def _split_aliases(value: str | None) -> list[str]:
    """Alias séparés par une barre verticale dans clean_esco.py."""
    return [alias.strip() for alias in (value or "").split("|") if alias.strip()]


def load_extra_terms(path: Path = TERMS_FILE) -> list[tuple[str, ...]]:
    """Une ligne par outil : ``Kubernetes | K8s``. Lignes vides et ``#`` en tête ignorées.

    ``~ Sales | Selling`` : mots trop généraux, retenus seulement dans une rubrique Compétences.
    """
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [tuple(_split_aliases(line)) for line in lines if line and not line.startswith("# ")]


def _key(surface: str) -> str:
    return " ".join(surface.split()).casefold()


def _is_noise(alias: str) -> bool:
    """Alias trop général pour prouver une compétence."""
    single = " " not in alias and "-" not in alias
    return bool(_DANGLING.search(alias)) or (single and alias.islower() and alias not in KEPT_ALIASES)


def _stem(expression: str) -> tuple[str, ...]:
    """Forme grossière, pour rapprocher « company policies » de « company policy »."""
    return tuple(re.sub(r"(?:ing|ies|es|s|e|y)$", "", word) for word in _key(expression).split())


def _entry(surface: str, name: str, method: str, ids: Iterable[str], skills_only: bool = False) -> Entry:
    key = _key(surface)
    return Entry(
        surface=surface,
        name=name,
        method=method,
        ids=tuple(sorted(ids)),
        needs_context=key in COMMON_WORDS or len(key) == 1,
        strict=key not in PRODUCT_NAMES,
        skills_only=skills_only,
        exact_case=method == "alias" and surface.isupper() and len(surface) <= _SHORT_ACRONYM,
    )


class Lexicon:
    """Expressions connues et recherche rapide dans un texte."""

    def __init__(self, entries: dict[str, Entry], labels: dict[str, str]):
        self._nlp = spacy.blank("en")
        self._nlp.max_length = 5_000_000
        _build_tokenizer(self._nlp)
        self.entries = entries
        self.labels = labels
        self._matcher = PhraseMatcher(self._nlp.vocab, attr="LOWER")
        for key in entries:
            self._matcher.add(key, [self._nlp.make_doc(key)])
        # Toute l'entrée compte : un nom affiché ou une règle qui change doit faire réindexer C2.
        content = "\n".join(repr(entry) for _, entry in sorted(entries.items()))
        self.version = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def from_rows(
        cls,
        rows: Iterable[Mapping[str, str | None]],
        extra_terms: Iterable[tuple[str, ...]] = (),
        id_column: str = "skill_id",
    ) -> Lexicon:
        """Construit le lexique depuis les lignes ESCO.

        Le libellé officiel l'emporte sur l'alias. À égalité, tous les concepts
        possibles sont gardés : l'expression est alors ambiguë, sans identifiant.
        ``extra_terms`` regroupe les graphies d'un même outil : la première sert à
        l'affichage, et le groupe hérite du concept ESCO de l'une d'elles, s'il existe.
        """
        found: dict[str, dict[str, set[str]]] = {}
        surfaces: dict[str, str] = {}
        labels: dict[str, str] = {}

        def add(surface: str, method: str, concept: str) -> None:
            key = _key(surface)
            if key not in REJECTED and any(c.isalpha() for c in key):
                found.setdefault(key, {}).setdefault(method, set()).add(concept)
                surfaces.setdefault(key, surface)

        for row in rows:
            concept, label = row[id_column], (row["preferred_label"] or "").strip()
            if not concept or not label:
                continue
            labels[concept] = label
            add(label, "exact", concept)
            short = _QUALIFIER.sub("", label)
            if short != label:
                add(short, "alias", concept)
            for alias in _split_aliases(row.get("alternative_labels")):
                if not _is_noise(alias):
                    add(alias, "alias", concept)

        entries = {}
        for key, by_method in found.items():
            method = "exact" if "exact" in by_method else "alias"
            label = labels[next(iter(by_method[method]))]
            # Une même compétence au singulier et au pluriel ne doit s'afficher qu'une fois.
            name = label if len(by_method[method]) == 1 and _stem(label) == _stem(key) else surfaces[key]
            entries[key] = _entry(surfaces[key], name, method, by_method[method])
        for group in extra_terms:
            skills_only = group[0].startswith("~")
            group = (group[0].lstrip("~ "), *group[1:])
            known = [entries[_key(surface)] for surface in group if _key(surface) in entries]
            best = [e for e in known if e.method == "exact"] or known
            ids = {concept for entry in best for concept in entry.ids}
            for surface in group:
                present = entries.get(_key(surface))
                method = present.method if present else ("alias" if ids else "term")
                entries[_key(surface)] = _entry(surface, group[0], method, ids, skills_only and _key(surface) not in entries)
        return cls(entries, labels)

    def find(self, text: str) -> list[tuple[Span, Entry]]:
        """Mentions trouvées, la plus longue gagne : « SQL Server » avant « SQL »."""
        doc: Doc = self._nlp.make_doc(text)
        spans = filter_spans(self._matcher(doc, as_spans=True))
        mentions = [((s.start_char, s.end_char), self.entries[s.label_]) for s in spans]
        return [(span, entry) for span, entry in mentions if not entry.exact_case or text[slice(*span)] == entry.surface]

def read_csv(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(10_000_000)
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


@lru_cache(maxsize=1)
def load_lexicons(data: Path = DATA) -> tuple[Lexicon, Lexicon]:
    """Compétences et métiers ESCO, lus dans ``data/processed/``. Construits une fois : plusieurs secondes."""
    skills = Lexicon.from_rows(read_csv(data / "skills" / "esco_skills_clean.csv"), load_extra_terms())
    occupations = Lexicon.from_rows(read_csv(data / "skills" / "esco_occupations_clean.csv"), id_column="occupation_id")
    return skills, occupations
