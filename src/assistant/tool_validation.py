"""Validate and normalize TalentFlow AI tool arguments.

Re-exports canonical validators from `src.assistant.tool_contracts` to keep
a single source of truth shared between the assistant and benchmarks.
"""

from src.assistant.tool_contracts import (
    AnalyzeCVArguments,
    GenerateInterviewArguments,
    GetJobArguments,
    GetRecruitmentStatusArguments,
    ListJobsArguments,
    MatchCandidateArguments,
    QuantityArguments,
    RecommendCandidatesArguments,
    SearchCandidatesArguments,
    TOOL_VALIDATORS,
    ToolArguments,
    ToolResult,
    validate_tool_arguments,
)

__all__ = [
    "AnalyzeCVArguments",
    "GenerateInterviewArguments",
    "GetJobArguments",
    "GetRecruitmentStatusArguments",
    "ListJobsArguments",
    "MatchCandidateArguments",
    "QuantityArguments",
    "RecommendCandidatesArguments",
    "SearchCandidatesArguments",
    "TOOL_VALIDATORS",
    "ToolArguments",
    "ToolResult",
    "validate_tool_arguments",
]
