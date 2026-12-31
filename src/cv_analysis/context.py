"""Négation et intention : une compétence citée n'est pas toujours acquise.

Principe inspiré de NegEx : un déclencheur (« aucune expérience ») ouvre une
portée, qui suit une énumération et s'arrête dès que la phrase change d'idée.

    Not familiar with AWS, strong SQL   -> AWS nié, SQL attesté
    No experience with Docker, Kubernetes or AWS -> les trois sont niés
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right

from src.cv_analysis.domain import Span, Status

_I = re.IGNORECASE

# Point suivi d'un blanc : « .NET » et « Node.js » ne coupent pas la phrase.
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|[\n;•●▪*]")

_KNOWLEDGE = (
    r"(?:experience|knowledge|exposure|familiarity|background|skills?|proficiency"
    r"|expérience|connaissances?|notions?|maîtrise|pratique|compétences?)"
)
_NEGATION = re.compile(
    rf"\b(?:no|without|lack(?:s|ing)?(?:\s+of)?|zero|aucune?s?|sans)\s+(?:\w+\s+){{0,2}}?(?!(?-i:Skills)\b){_KNOWLEDGE}\b"  # « no restriction Skills Python » : un titre
    r"(?!\s+(?:is\s+|are\s+)?(?:required|needed|necessary|requise?|nécessaire))"
    r"|\bnot\s+(?:yet\s+|very\s+|really\s+)?(?:familiar|experienced|proficient|skilled|comfortable|used|worked|trained)\b"
    r"|\b(?:never|haven['’]?t|hasn['’]?t|have\s+not|has\s+not)\s+(?:yet\s+)?(?:used|worked|touched|practi[cs]ed|learned|tried)\b"
    r"|(?<!\bwho\s)\b(?:don['’]?t|do\s+not|does\s+not|doesn['’]?t)\s+(?:know|master|use)\b"
    r"|\bjamais\s+(?:utilisé|travaillé|pratiqué|touché|appris)e?s?\b"
    r"|\bpas\s+(?:encore\s+)?(?:utilisé|travaillé|pratiqué|appris)e?s?\b"
    rf"|\bpas\s+(?:encore\s+)?(?:d['’]\s?|de\s+){_KNOWLEDGE}\b"
    r"|\bne\s+(?:connais|connaît|maîtrise|sais|possède)\s+pas\b"
    r"|\b(?:no|aucune?|pas\s+de)(?=\s+\S+\s*(?:[.,;)\n]|$))",
    _I,
)
_NEGATION_AFTER = re.compile(
    rf"\s*[:(–—=-]*\s*(?:none\b|néant\b|not\s+(?:used|known|familiar)\b|never\s+used\b|jamais\s+utilisé"
    rf"|non\s+(?:maîtrisé|utilisé|connu)|(?:no|aucune?|pas\s+d['’e]\s?)\s*{_KNOWLEDGE})",
    _I,
)
_PLAN = re.compile(
    r"\b(?:plan(?:s|ning)?|want(?:s|ing)?|wish(?:es|ing)?|hop(?:e|es|ing)|eager|keen|willing|(?:would\s+)?like)\s+to\s+"
    r"(?:learn|discover|study|explore|get\s+(?:trained|certified))\b"
    r"|\binterested\s+in\s+learning\b|\b(?:currently|still)\s+learning\b"
    r"|\b(?:souhait\w*|désir\w*|aimerai\w*|envie\s+d['’]e?|envisag\w*\s+d['’]e?)\s*(?:e\s+)?(?:apprendre|découvrir|acquérir|(?:me|se)\s+former)\b"
    r"|\ben\s+cours\s+d['’]apprentissage\b|\bà\s+apprendre\b|\b(?:prochaine|future)\s+(?:formation|certification)\b",
    _I,
)
_TRAINING = re.compile(r"\b(?:formation|certification|training|course|cours|apprentissage)\b[^,;]{0,30}$", _I)
_SCHEDULED = re.compile(r"^[^,;]{0,30}?\b(?:prévue?s?|planned|scheduled|upcoming|à\s+venir|envisagée?s?)\b", _I)

_CONTRAST = re.compile(r"\b(?:but|however|although|though|mais|cependant|toutefois|par\s+contre|en\s+revanche)\b", _I)
_LINK = re.compile(r"\s*(?:,|/|\bas\s+well\s+as\b|\b(?:and|et|or|nor|ou|ni)\b)\s*", _I)
_ALWAYS_LINKS = re.compile(r"\b(?:or|nor|ou|ni)\b", _I)
_FILLERS = re.compile(r"\b(?:with|in|of|on|the|any|avec|en|de|du|des|sur|le|la|les)\b|\bd['’]|\bl['’]|[\s.:()\"'-]", _I)

_LEVEL_AFTER = re.compile(
    r"\s*[:(–-]?\s*(?:avancée?|confirmée?|expert\w*|courante?|maîtrisée?|solide|advanced|proficient|fluent|intermediate|\d+\+?\s*(?:ans|years?|yrs))\b",
    _I,
)

_MAX_GAP_WORDS = 6
_WINDOW = 300  # caractères lus autour d'une mention : garde un temps linéaire sur un texte sans phrase


def sentence_bounds(text: str) -> list[int]:
    """Positions de début de chaque phrase ou ligne."""
    return [0] + [m.end() for m in _SENTENCE_END.finditer(text)]


def _scope(text: str, start: int, end: int, mentions: list[Span]) -> set[Span]:
    """Mentions touchées par un déclencheur placé juste avant ``start``."""
    end = min(end, start + _WINDOW)
    contrast = _CONTRAST.search(text, start, end)
    if contrast:
        end = contrast.start()
    touched: set[Span] = set()
    cursor = start
    for mention in mentions[bisect_left(mentions, (start, start)) :]:
        if mention[1] > end:
            break
        between = text[cursor : mention[0]]
        if not touched:
            # Première mention : peu de mots, et pas de virgule qui change de sujet.
            if len(between.split()) > _MAX_GAP_WORDS or "," in between:
                break
        else:
            link = _LINK.match(between)
            if not link:
                break
            new_words = _FILLERS.sub("", between[link.end() :]) or _LEVEL_AFTER.match(text, mention[1], end)
            if new_words and not _ALWAYS_LINKS.search(between):
                break  # « , strong SQL » ou « , SQL avancé » : l'idée a changé
        touched.add(mention)
        cursor = mention[1]
    return touched


def classify_mentions(text: str, mentions: list[Span]) -> dict[Span, Status]:
    """Statut de chaque mention, déduit de sa phrase uniquement."""
    status = {m: Status.ACCEPTED for m in mentions}
    starts = sentence_bounds(text)

    by_sentence: dict[int, list[Span]] = {}
    for mention in sorted(mentions):
        by_sentence.setdefault(bisect_right(starts, mention[0]) - 1, []).append(mention)

    for index, group in by_sentence.items():
        begin = starts[index]
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        for mention in group:
            before = text[max(begin, mention[0] - _WINDOW) : mention[0]]
            after = text[mention[1] : min(end, mention[1] + _WINDOW)]
            if _TRAINING.search(before) and _SCHEDULED.search(after):
                status[mention] = Status.PLANNED
        for trigger in _PLAN.finditer(text, begin, end):
            for mention in _scope(text, trigger.end(), end, group):
                status[mention] = Status.PLANNED
        # La négation passe en dernier : elle l'emporte sur l'intention.
        for trigger in _NEGATION.finditer(text, begin, end):
            for mention in _scope(text, trigger.end(), end, group):
                status[mention] = Status.NEGATED
        for mention in group:
            if _NEGATION_AFTER.match(text, mention[1], min(end, mention[1] + _WINDOW)):
                status[mention] = Status.NEGATED
    return status
