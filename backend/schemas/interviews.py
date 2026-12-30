"""Pydantic schemas for Module 6: LLM Interview Generation."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

InterviewType = Literal["hr", "technical", "mixed"]
InterviewLanguage = Literal["fr", "en"]
QuestionCount = Literal[5, 10, 15]

_TYPE_ALIASES = {
    "rh": "hr",
    "hr": "hr",
    "technique": "technical",
    "technical": "technical",
    "mixte": "mixed",
    "mixed": "mixed",
}


class InterviewGenerateRequest(BaseModel):
    job_id: str = Field(..., min_length=1, max_length=100)
    candidate_id: str = Field(..., min_length=1, max_length=100)
    interview_type: InterviewType = "technical"
    language: InterviewLanguage = "fr"
    question_count: QuestionCount = 5

    @field_validator("job_id", "candidate_id")
    @classmethod
    def strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Ce champ ne peut pas être vide.")
        return cleaned

    @field_validator("interview_type", mode="before")
    @classmethod
    def normalize_interview_type(cls, v: str) -> str:
        if isinstance(v, str):
            mapped = _TYPE_ALIASES.get(v.strip().lower())
            if mapped:
                return mapped
        raise ValueError("interview_type doit être 'hr', 'technical' ou 'mixed'.")


class InterviewQuestion(BaseModel):
    question: str = Field(..., min_length=5)
    evaluation_criteria: str = Field(..., min_length=5)


class InterviewCategory(BaseModel):
    name: str = Field(..., min_length=2)
    questions: list[InterviewQuestion] = Field(..., min_length=1)


class LLMInterviewOutput(BaseModel):
    categories: list[InterviewCategory] = Field(..., min_length=1)

    def total_questions(self) -> int:
        return sum(len(cat.questions) for cat in self.categories)


class InterviewResponse(BaseModel):
    interview_id: str
    job_id: str
    candidate_id: str
    interview_type: InterviewType
    language: InterviewLanguage
    question_count: int
    model_name: str
    categories: list[InterviewCategory]
    created_at: Optional[datetime] = None
    job_title: Optional[str] = None
    company_name: Optional[str] = None
    category: Optional[str] = None


class InterviewListResponse(BaseModel):
    total: int
    interviews: list[InterviewResponse]


class LLMHealthResponse(BaseModel):
    status: Literal["available", "unavailable"]
    provider: str
    model_name: str
    detail: str
