"""Du texte aux compétences : repérer, écarter les faux amis, relier à ESCO."""

from __future__ import annotations

import re
from bisect import bisect_right

from src.cv_analysis.context import classify_mentions, sentence_bounds
from src.cv_analysis.domain import SkillFact, Span, Status
from src.cv_analysis.lexicon import Entry, Lexicon
from src.cv_analysis.sections import SKILLS, Sections

# « Languages: R » ou « langage Go » : le mot précédent annonce un outil.
_CUE = re.compile(
    r"(?:languages?|langages?|programming(?:\s+in)?|coding\s+in|written\s+in|développement\s+(?:en|avec)|frameworks?"
    r"|skills?|compétences?|technolog(?:y|ies)|technologies|tools?|outils?|logiciels?|software|microsoft|ms|using|databases?)"
    r"\s*[:=–-]?\s*$",
    re.IGNORECASE,
)
# « R- Exprience - 12 months » : format (et faute de frappe) d'une des deux sources du corpus.
_CUE_AFTER = re.compile(r"\s*[-:]\s*Expe?rience\s*-", re.IGNORECASE)
_YEAR_AFTER = re.compile(r"\s*['’]?(?:19|20)?\d\d\b")  # « Spring 2014 », « Spring '14 »
_ONLY_SEPARATORS = re.compile(r"(?:[\s,/|;•●▪*()+-]|\band\b|\bet\b|\bor\b|\bou\b)*", re.IGNORECASE)


def _confirmed(text: str, mentions: list[tuple[Span, Entry]]) -> set[Span]:
    """Mentions sûres. Un mot courant doit prouver qu'il désigne un outil."""
    safe = {span for span, entry in mentions if not entry.needs_context}
    starts = sentence_bounds(text)

    def looks_technical(index: int) -> bool:
        (start, end), entry = mentions[index]
        if _CUE_AFTER.match(text, end):
            return True  # « excel- Exprience - 24 months » : déclaration explicite, casse indifférente
        if text[start:end] != entry.surface:
            return False  # « go » n'est pas « Go »
        if entry.strict and end - start > 1 and _YEAR_AFTER.match(text, end):
            return False
        if _CUE.search(text[max(0, start - 40) : start]):
            return True
        for neighbour in (index - 1, index + 1):
            if 0 <= neighbour < len(mentions) and mentions[neighbour][0] in safe:
                first, second = sorted((mentions[index][0], mentions[neighbour][0]))
                if _ONLY_SEPARATORS.fullmatch(text[first[1] : second[0]]):
                    return True
        opens_sentence = not text[starts[bisect_right(starts, start) - 1] : start].strip()
        return not entry.strict and not opens_sentence

    # Deux passages : « Go, Rust, Python » se confirme de proche en proche.
    order = range(len(mentions))
    for indexes in (order, reversed(order)):
        for index in indexes:
            if mentions[index][0] not in safe and looks_technical(index):
                safe.add(mentions[index][0])
    return safe


def extract_skills(text: str, lexicon: Lexicon, layout: Sections) -> tuple[SkillFact, ...]:
    """Toutes les mentions, y compris niées ou incertaines, avec leur preuve."""
    mentions = [
        (span, entry) for span, entry in lexicon.find(text) if not entry.skills_only or layout.at(span[0]) == SKILLS
    ]
    safe = _confirmed(text, mentions)
    status = classify_mentions(text, [span for span, _ in mentions])

    facts = []
    for span, entry in mentions:
        state = status[span] if span in safe else Status.UNCERTAIN
        concept = entry.ids[0] if len(entry.ids) == 1 else None
        facts.append(
            SkillFact(
                label=text[span[0] : span[1]],
                skill_id=concept,
                span=span,
                method=entry.method if state is Status.ACCEPTED else "context",
                status=state,
                name=entry.name,
                esco_label=lexicon.labels.get(concept) if concept else None,
                candidates=entry.ids if len(entry.ids) > 1 else (),
            )
        )
    return tuple(facts)
