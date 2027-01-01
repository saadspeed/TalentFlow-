"""Single source of truth for TalentFlow AI assistant tool contracts.

Defines:
- Strict Pydantic v2 argument validators with safe normalization.
- Standardized tool result envelope and error codes.
- Ollama/LangChain-compatible JSON tool schemas generated from the same registry.
- Mapping metadata toward backend/frontend API contracts.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


CANDIDATE_ID_PATTERN = r"^cand_[0-9]{5}$"
JOB_ID_PATTERN = r"^job_[0-9]{5}$"

MAX_TOP_K = 100
MAX_INTERVIEW_QUESTIONS = 50


class ToolArguments(BaseModel):
    """Base strict Pydantic model for all assistant tool arguments."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )


class QuantityArguments(ToolArguments):
    """Shared safe integer normalization for LLM quantity arguments."""

    @field_validator(
        "top_k",
        "number_of_questions",
        mode="before",
        check_fields=False,
    )
    @classmethod
    def normalize_integer(cls, value: Any) -> int:
        if type(value) is int:
            return value

        if isinstance(value, str):
            stripped = value.strip()
            if re.fullmatch(r"[0-9]{1,9}", stripped):
                return int(stripped)

        raise ValueError("Expected a positive integer.")


class SearchCandidatesArguments(QuantityArguments):
    """Arguments for `search_candidates` (Module 2)."""

    query: str = Field(
        min_length=1,
        max_length=500,
        description="Candidate search criteria.",
    )
    filters: dict[str, Any] = Field(
        description=(
            "Explicit search filters. "
            "Use an empty object if none are specified."
        ),
    )
    top_k: int = Field(
        gt=0,
        le=MAX_TOP_K,
        description="Requested number of results.",
    )


class AnalyzeCVArguments(ToolArguments):
    """Arguments for `analyze_cv` (Module 3)."""

    candidate_id: str = Field(
        pattern=CANDIDATE_ID_PATTERN,
        description="Exact candidate identifier (format: cand_00001).",
    )


class MatchCandidateArguments(AnalyzeCVArguments):
    """Arguments for `match_candidate` (Module 4)."""

    job_id: str = Field(
        pattern=JOB_ID_PATTERN,
        description="Exact job offer identifier (format: job_00001).",
    )


class RecommendCandidatesArguments(QuantityArguments):
    """Arguments for `recommend_candidates` (Module 5)."""

    job_id: str = Field(
        pattern=JOB_ID_PATTERN,
        description="Exact job offer identifier (format: job_00001).",
    )
    top_k: int = Field(
        gt=0,
        le=MAX_TOP_K,
        description="Requested number of results.",
    )


class GenerateInterviewArguments(QuantityArguments):
    """Arguments for `generate_interview` (Module 6)."""

    candidate_id: str = Field(
        pattern=CANDIDATE_ID_PATTERN,
        description="Exact candidate identifier (format: cand_00001).",
    )
    job_id: str = Field(
        pattern=JOB_ID_PATTERN,
        description="Exact job offer identifier (format: job_00001).",
    )
    number_of_questions: int = Field(
        gt=0,
        le=MAX_INTERVIEW_QUESTIONS,
        description="Requested number of questions.",
    )


class GetJobArguments(ToolArguments):
    """Arguments for `get_job` (Module 1)."""

    job_id: str = Field(
        pattern=JOB_ID_PATTERN,
        description="Exact job offer identifier (format: job_00001).",
    )


class ListJobsArguments(ToolArguments):
    """Arguments for `list_jobs` (Module 1)."""


class GetRecruitmentStatusArguments(ToolArguments):
    """Arguments for `get_recruitment_status` (Module 8)."""

    job_id: str = Field(
        pattern=JOB_ID_PATTERN,
        description="Exact job offer identifier (format: job_00001).",
    )


class SearchHRDocumentsArguments(QuantityArguments):
    """Arguments for `search_hr_documents` (HR Knowledge Base RAG — C5)."""

    query: str = Field(
        min_length=2,
        max_length=500,
        description="Question or keywords to search inside internal HR policy/guide documents.",
    )
    top_k: int = Field(
        default=4,
        gt=0,
        le=10,
        description="Maximum number of document passages to retrieve.",
    )


class ToolResult(BaseModel):
    """Standardized response envelope returned by every assistant tool adapter."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    status: Literal[
        "ok",
        "success",
        "unavailable",
        "partial",
        "not_found",
        "validation_error",
        "execution_error",
        "unauthorized",
        "error",
    ]
    data: dict[str, Any] | list[Any] | None = None
    message: str | None = None
    error_code: str | None = None
    sources: list[dict[str, str]] = Field(default_factory=list)


@dataclass(frozen=True)
class ToolContract:
    """Declarative specification of one TalentFlow AI assistant tool."""

    name: str
    module: str
    description: str
    validator: type[ToolArguments]
    backend_endpoint: str
    contract_status: Literal["confirmed", "to_validate_with_team"]
    notes: str = ""

    def to_ollama_schema(self) -> dict[str, Any]:
        """Build an Ollama/LangChain-compatible JSON function schema."""
        raw_schema = self.validator.model_json_schema()
        properties: dict[str, Any] = {}
        for prop_name, prop_def in raw_schema.get("properties", {}).items():
            clean_prop: dict[str, Any] = {}
            prop_type = prop_def.get("type")
            if prop_type:
                clean_prop["type"] = prop_type
            elif "anyOf" in prop_def:
                types = [item.get("type") for item in prop_def["anyOf"] if item.get("type")]
                if types:
                    clean_prop["type"] = types[0]
            if "description" in prop_def:
                clean_prop["description"] = prop_def["description"]
            if "exclusiveMinimum" in prop_def:
                clean_prop["minimum"] = prop_def["exclusiveMinimum"] + 1
            elif "minimum" in prop_def:
                clean_prop["minimum"] = prop_def["minimum"]
            if "maximum" in prop_def:
                clean_prop["maximum"] = prop_def["maximum"]
            properties[prop_name] = clean_prop

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(raw_schema.get("required", [])),
                    "additionalProperties": False,
                },
            },
        }


TOOL_CONTRACTS: tuple[ToolContract, ...] = (
    ToolContract(
        name="search_candidates",
        module="Module 2 - Recherche intelligente",
        description=(
            "Search candidates using skills, experience "
            "or professional criteria."
        ),
        validator=SearchCandidatesArguments,
        backend_endpoint="POST /api/search",
        contract_status="to_validate_with_team",
        notes=(
            "C5 exposes {query, filters, top_k}; frontend API_CONTRACTS.md "
            "expects {query, category, limit}. Adapter translates filters.category "
            "and top_k -> limit."
        ),
    ),
    ToolContract(
        name="analyze_cv",
        module="Module 3 - Analyse CV",
        description=(
            "Analyze the CV of a specific candidate "
            "and extract professional information."
        ),
        validator=AnalyzeCVArguments,
        backend_endpoint="GET /api/candidates/{candidate_id}/analysis",
        contract_status="confirmed",
    ),
    ToolContract(
        name="match_candidate",
        module="Module 4 - Matching candidat-offre",
        description=(
            "Compare a specific candidate with "
            "a specific job offer."
        ),
        validator=MatchCandidateArguments,
        backend_endpoint="POST /api/matching",
        contract_status="confirmed",
    ),
    ToolContract(
        name="recommend_candidates",
        module="Module 5 - Recommandation",
        description=(
            "Recommend the most suitable candidates "
            "for a specific job offer."
        ),
        validator=RecommendCandidatesArguments,
        backend_endpoint="GET /api/recommendations/{job_id}?limit={top_k}",
        contract_status="confirmed",
        notes="Adapter maps top_k -> limit query parameter.",
    ),
    ToolContract(
        name="generate_interview",
        module="Module 6 - Preparation entretiens",
        description=(
            "Generate professional interview questions "
            "for a candidate and a job offer."
        ),
        validator=GenerateInterviewArguments,
        backend_endpoint="POST /api/interviews/generate",
        contract_status="to_validate_with_team",
        notes=(
            "C5 exposes {candidate_id, job_id, number_of_questions}; "
            "frontend API_CONTRACTS.md expects {job_id, candidate_id, interview_type}. "
            "Adapter should support both or default interview_type='technique'."
        ),
    ),
    ToolContract(
        name="get_job",
        module="Module 1 - Gestion des offres",
        description="Retrieve information about a specific job offer.",
        validator=GetJobArguments,
        backend_endpoint="GET /api/jobs/{job_id}",
        contract_status="confirmed",
    ),
    ToolContract(
        name="list_jobs",
        module="Module 1 - Gestion des offres",
        description="List available job offers.",
        validator=ListJobsArguments,
        backend_endpoint="GET /api/jobs",
        contract_status="confirmed",
    ),
    ToolContract(
        name="get_recruitment_status",
        module="Module 8 - Suivi du recrutement",
        description=(
            "Retrieve the recruitment pipeline status and applications "
            "for a specific job offer."
        ),
        validator=GetRecruitmentStatusArguments,
        backend_endpoint="GET /api/tracking?job_id={job_id}",
        contract_status="to_validate_with_team",
        notes=(
            "Present in frontend/API_CONTRACTS.md (GET /api/tracking?job_id=...) "
            "and required by test benchmark scenarios BENCH_059 and BENCH_060."
        ),
    ),
    ToolContract(
        name="search_hr_documents",
        module="Base documentaire RH (RAG) — Aymane (C5)",
        description=(
            "Search internal authorized HR policy documents, recruitment guides, "
            "and interview procedures. Never use search_candidates for HR policies."
        ),
        validator=SearchHRDocumentsArguments,
        backend_endpoint="POST /api/assistant/kb/search",
        contract_status="confirmed",
    ),
)

TOOL_REGISTRY: dict[str, ToolContract] = {
    contract.name: contract for contract in TOOL_CONTRACTS
}

TOOL_VALIDATORS: dict[str, type[ToolArguments]] = {
    contract.name: contract.validator for contract in TOOL_CONTRACTS
}


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return independent copies of all Ollama-compatible tool schemas."""
    return deepcopy([contract.to_ollama_schema() for contract in TOOL_CONTRACTS])


def get_tool_names() -> list[str]:
    """Return all supported tool names in canonical order."""
    return [contract.name for contract in TOOL_CONTRACTS]


def validate_tool_arguments(
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Validate and safely normalize tool arguments against the canonical registry."""
    if name not in TOOL_VALIDATORS:
        raise ValueError(f"Unknown tool: {name}")

    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a dictionary.")

    validator = TOOL_VALIDATORS[name]
    validated = validator.model_validate(arguments)
    return validated.model_dump()
