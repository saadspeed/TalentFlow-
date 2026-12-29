"""Réponse publique de l'analyse de CV (frontend/API_CONTRACTS.md, section 2)."""

from pydantic import BaseModel, ConfigDict, Field


class CandidateAnalysis(BaseModel):
    """Cinq champs, sans extrait de CV. ``extra="forbid"`` bloque toute fuite d'un champ interne."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    skills: list[str]
    esco_normalized_skills: list[str]
    experience_years: float | None = Field(ge=0, description="null = durée inconnue, 0 = aucune durée")
    education: list[str]
