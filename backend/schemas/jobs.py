"""Pydantic schemas for Module 1: Job Offers CRUD."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

JobStatus = Literal["published", "closed", "archived"]


def _strip_required(value: str, field_label: str, min_len: int) -> str:
    cleaned = value.strip()
    if len(cleaned) < min_len:
        raise ValueError(f"{field_label} doit contenir au moins {min_len} caractères.")
    return cleaned


class JobCreate(BaseModel):
    job_title: str = Field(..., min_length=3, max_length=255)
    company_name: str = Field(..., min_length=2, max_length=255)
    job_description: str = Field(..., min_length=20)
    location: Optional[str] = Field(default=None, max_length=255)
    contract_type: Optional[str] = Field(default=None, max_length=100)

    @field_validator("job_title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        return _strip_required(v, "L'intitulé du poste", 3)

    @field_validator("company_name")
    @classmethod
    def validate_company(cls, v: str) -> str:
        return _strip_required(v, "Le nom de l'entreprise", 2)

    @field_validator("job_description")
    @classmethod
    def validate_description(cls, v: str) -> str:
        return _strip_required(v, "La description du poste", 20)

    @field_validator("location", "contract_type")
    @classmethod
    def strip_optional(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned or None


class JobUpdate(JobCreate):
    status: Optional[JobStatus] = None


class JobStatusUpdate(BaseModel):
    status: JobStatus


class JobSummary(BaseModel):
    job_id: str
    job_title: str
    company_name: str
    location: Optional[str] = None
    contract_type: Optional[str] = None
    status: JobStatus = "published"
    description_length: int
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class JobDetail(JobSummary):
    job_description: str


class JobListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    data: list[JobSummary]
