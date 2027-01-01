"""Unit tests for Phase 2: Deterministic Explainable AI (XAI) cards."""

from __future__ import annotations

from src.assistant.explainability import build_explainability_cards


def test_matching_card_preserves_real_scores_and_distinguishes_missing_vs_unavailable():
    tool_results = [
        {
            "tool": "match_candidate",
            "status": "ok",
            "data": {
                "candidate_id": "cand_02590",
                "job_id": "job_00001",
                "score": 0.457,
                "score_breakdown": {
                    "semantic_score": 0.62,
                    "skills_score": 0.35,
                },
                "matched_skills": ["Python", "SQL"],
                "missing_skills": ["Kubernetes"],
                "unknown_skills": ["Docker"],
            },
        }
    ]
    cards = build_explainability_cards(tool_results)
    assert len(cards) == 1
    c = cards[0]
    assert c.score_type == "matching_score"
    assert c.score_value == 0.457
    assert c.score_scale == "0-1"
    assert len(c.criteria) == 2
    assert c.verified_strengths == ["Python", "SQL"]
    assert c.confirmed_missing == ["Kubernetes"]
    assert any("Docker" in u for u in c.unavailable_fields)
    assert "candidate:cand_02590" in c.sources
    assert "job:job_00001" in c.sources
    assert "recruteur humain" in c.limitations


def test_search_card_is_distinct_from_matching_and_never_invents_subscores():
    cards = build_explainability_cards(
        [
            {
                "tool": "search_candidates",
                "status": "success",
                "data": {
                    "results": [
                        {
                            "candidate_id": "cand_00001",
                            "relevance_score": 0.8123,
                            "matched_skills": ["Python"],
                        }
                    ]
                },
            }
        ]
    )
    assert len(cards) == 1
    c = cards[0]
    assert c.score_type == "search_relevance"
    assert c.score_value == 0.8123
    assert c.criteria == []
    assert "distinct d'un score de matching" in c.limitations


def test_unavailable_or_failed_tool_produces_no_fake_cards():
    cards = build_explainability_cards(
        [
            {"tool": "match_candidate", "status": "unavailable", "data": {"score": 0.99}},
            {"tool": "search_candidates", "status": "error", "data": {}},
        ]
    )
    assert cards == []


def test_cv_analysis_card_marks_missing_experience_and_education_as_unavailable():
    cards = build_explainability_cards(
        [
            {
                "tool": "analyze_cv",
                "status": "ok",
                "data": {"candidate_id": "cand_00100", "skills": ["SQL"]},
            }
        ]
    )
    assert len(cards) == 1
    c = cards[0]
    assert c.score_type == "cv_profile_facts"
    assert c.score_value is None
    assert "experience_years" in c.unavailable_fields
    assert "education" in c.unavailable_fields
