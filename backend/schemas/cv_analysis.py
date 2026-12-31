"""Réponse publique de l'analyse de CV (frontend/API_CONTRACTS.md, section 2)."""

from pydantic import BaseModel, ConfigDict, Field


class Internship(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: str = Field(description="AAAA-MM, ou AAAA si le CV ne donne que l'année")
    end: str | None = Field(description="null = stage en cours")
    months: int | None = Field(description="null = durée inconnue")


class CandidateAnalysis(BaseModel):
    """Cinq champs d'origine, puis l'estimation et les stages. Sans extrait de CV. ``extra="forbid"`` bloque toute fuite d'un champ interne."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    skills: list[str]
    esco_normalized_skills: list[str]
    experience_years: float | None = Field(ge=0, description="null = durée inconnue, 0 = aucune durée")
    education: list[str]
    experience_is_estimated: bool = Field(description="« présent » a été lu à une date historique supposée")
    experience_reference_date: str | None = Field(description="AAAA-MM de cette date, null si rien n'est estimé")
    internships: list[Internship] = Field(description="non comptés dans experience_years")
