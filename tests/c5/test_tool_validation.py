"""Unit tests for tool argument validation."""

import pytest

from src.assistant.tool_validation import (
    TOOL_VALIDATORS,
    validate_tool_arguments,
)


@pytest.mark.parametrize(
    "name, arguments",
    [
        (
            "search_candidates",
            {"query": "Python", "filters": {}, "top_k": 5},
        ),
        ("analyze_cv", {"candidate_id": "cand_00001"}),
        (
            "match_candidate",
            {
                "candidate_id": "cand_00001",
                "job_id": "job_00001",
            },
        ),
        (
            "recommend_candidates",
            {"job_id": "job_00001", "top_k": 5},
        ),
        (
            "generate_interview",
            {
                "candidate_id": "cand_00001",
                "job_id": "job_00001",
                "number_of_questions": 3,
            },
        ),
        ("get_job", {"job_id": "job_00001"}),
        ("list_jobs", {}),
        ("get_recruitment_status", {"job_id": "job_00001"}),
    ],
)
def test_valid_tools(name, arguments):
    assert validate_tool_arguments(name, arguments) == arguments


def test_validator_count():
    assert len(TOOL_VALIDATORS) == 9  # 8 business tools + search_hr_documents (HR RAG)


def test_normalize_integer():
    raw = {
        "query": "Python and SQL",
        "filters": {},
        "top_k": "5",
    }

    result = validate_tool_arguments(
        "search_candidates", raw
    )

    assert result["top_k"] == 5
    assert type(result["top_k"]) is int
    assert raw["top_k"] == "5"


def test_normalize_interview_quantity():
    result = validate_tool_arguments(
        "generate_interview",
        {
            "candidate_id": "cand_00001",
            "job_id": "job_00001",
            "number_of_questions": "3",
        },
    )

    assert result["number_of_questions"] == 3


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        5.5,
        5.0,
        True,
        False,
        None,
        "",
        "abc",
        "5.5",
        "-5",
        "0",
        [],
        {},
    ],
)
def test_invalid_quantity(value):
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "recommend_candidates",
            {
                "job_id": "job_00001",
                "top_k": value,
            },
        )


@pytest.mark.parametrize(
    "candidate_id",
    [
        "123",
        "candidate_00001",
        "cand_123",
        "cand_abcde",
        "",
        None,
        123,
    ],
)
def test_invalid_candidate_id(candidate_id):
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "analyze_cv",
            {"candidate_id": candidate_id},
        )


def test_invalid_job_id():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "get_job",
            {"job_id": "invalid"},
        )


def test_missing_argument():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "recommend_candidates",
            {"job_id": "job_00001"},
        )


def test_extra_argument():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "analyze_cv",
            {
                "candidate_id": "cand_00001",
                "unknown": "value",
            },
        )


def test_unknown_tool():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "unknown_tool", {}
        )


def test_empty_query():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "search_candidates",
            {
                "query": "",
                "filters": {},
                "top_k": 5,
            },
        )


def test_invalid_filters():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "search_candidates",
            {
                "query": "Python",
                "filters": [],
                "top_k": 5,
            },
        )


def test_list_jobs_extra_argument():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "list_jobs",
            {"top_k": 5},
        )


def test_whitespace_only_query():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "search_candidates",
            {"query": "   ", "filters": {}, "top_k": 5},
        )


def test_top_k_upper_bound():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "recommend_candidates",
            {"job_id": "job_00001", "top_k": 101},
        )


def test_interview_questions_upper_bound():
    with pytest.raises(ValueError):
        validate_tool_arguments(
            "generate_interview",
            {
                "candidate_id": "cand_00001",
                "job_id": "job_00001",
                "number_of_questions": 51,
            },
        )


def test_schemas_match_validators_single_source_of_truth():
    from mlops.benchmarks.tool_schemas import get_tool_names, get_tool_schemas

    names = get_tool_names()
    schemas = get_tool_schemas()
    assert set(names) == set(TOOL_VALIDATORS.keys())
    assert len(schemas) == len(TOOL_VALIDATORS)
    for schema in schemas:
        assert schema["type"] == "function"
        assert schema["function"]["parameters"]["additionalProperties"] is False