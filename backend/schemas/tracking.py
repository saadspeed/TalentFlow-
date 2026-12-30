"""Pydantic schemas for Module 8: Recruitment Tracking Pipeline."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

ApplicationStage = Literal[
    "received",
    "prescreening",
    "hr_interview",
    "tech_interview",
    "decision",
]


class ApplicationCreate(BaseModel):
    candidate_id: str = Field(..., min_length=1, max_length=100)
    job_id: str = Field(..., min_length=1, max_length=100)

    @field_validator("candidate_id", "job_id")
    @classmethod
    def strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Ce champ ne peut pas être vide.")
        return cleaned


class ApplicationStageUpdate(BaseModel):
    stage: ApplicationStage


class ApplicationItem(BaseModel):
    application_id: str
    candidate_id: str
    job_id: str
    stage: ApplicationStage
    job_title: Optional[str] = None
    company_name: Optional[str] = None
    category: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class ApplicationListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    applications: list[ApplicationItem]


class StageHistoryEntry(BaseModel):
    history_id: int
    application_id: str
    previous_stage: Optional[ApplicationStage] = None
    new_stage: ApplicationStage
    changed_at: datetime


class ApplicationHistoryResponse(BaseModel):
    application_id: str
    history: list[StageHistoryEntry]
