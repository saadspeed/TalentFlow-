"""Deterministic Explainable AI (XAI) builder for TalentFlow AI (C5 — Phase 2)."""

from src.assistant.explainability.builder import (
    ExplainabilityCard,
    ScoreCriterion,
    build_explainability_cards,
)

__all__ = [
    "ExplainabilityCard",
    "ScoreCriterion",
    "build_explainability_cards",
]
