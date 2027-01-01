"""Unit tests for Phase 8 Global MLOps: multi-module tracking, governance, registry, rollback, monitoring, privacy."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from mlops.config import config as mlops_config
from mlops.governance import (
    GovernanceThresholds,
    audit_directory_for_pii_and_secrets,
    evaluate_governance_gate,
)
from mlops.monitoring import MonitoringThresholds, evaluate_monitoring_snapshot
from mlops.registry import ModelManifest, ModelRegistryManager
from mlops.tracking import TrackingManager


def test_canonical_module_experiments_mapping():
    expected = {
        "search": "TalentFlow-Search",
        "cv_analysis": "TalentFlow-CV-Analysis",
        "matching": "TalentFlow-Matching",
        "recommendation": "TalentFlow-Recommendation",
        "interview": "TalentFlow-Interview",
        "llm": "TalentFlow-C5-LLM",
        "agent": "TalentFlow-C5-Agent",
    }
    for key, exp_name in expected.items():
        assert mlops_config.get_experiment_name(key) == exp_name

    with pytest.raises(ValueError):
        mlops_config.get_experiment_name("unknown_module")


def test_dvc_and_dependency_versions_traceability():
    tracker = TrackingManager()
    dvc_v = tracker.get_dvc_versions()
    assert dvc_v["dvc_raw_md5"].endswith(".dir")
    assert dvc_v["dvc_processed_md5"].endswith(".dir")

    deps = tracker.get_dependency_versions()
    assert "python=" in deps
    assert "mlflow=" in deps
    assert "langgraph=" in deps


def test_log_module_experiment_enforces_privacy_and_fallback():
    tracker = TrackingManager(tracking_uri="http://127.0.0.1:59999")

    # Reject sensitive hyperparameter keys
    with pytest.raises(ValueError, match="Forbidden sensitive"):
        tracker.log_module_experiment(
            module="search",
            model_name="demo",
            model_version="v1",
            metrics={"mrr_at_10": 0.8},
            hyperparameters={"candidate_email": "x@y.com"},
        )

    # Reject unsupported metrics for module
    with pytest.raises(ValueError, match="Unsupported metric"):
        tracker.log_module_experiment(
            module="search",
            model_name="demo",
            model_version="v1",
            metrics={"resume_text": 0.5},
        )

    # Graceful fallback when MLflow is unavailable
    res = tracker.log_module_experiment(
        module="search",
        model_name="demo",
        model_version="v1",
        metrics={"mrr_at_10": 0.8, "latency_seconds": 0.2},
        hyperparameters={"top_k": 10},
    )
    assert res["tracked"] is False
    assert res["experiment"] == "TalentFlow-Search"
    assert res["error"] is not None


def test_governance_gate_blocks_unapproved_and_low_quality_models():
    good_metrics = {
        "tool_accuracy": 0.95,
        "normalized_exact_match_rate": 0.90,
        "validation_error_rate": 0.0,
        "failure_count": 0,
        "unavailable_tool_honesty_rate": 0.95,
    }
    good_repro = {
        "mlflow_run_id": "run_123",
        "git_commit": "abc1234",
        "dataset_sha256": "a" * 64,
        "git_dirty": False,
    }

    # Missing human approval -> blocked
    blocked_human = evaluate_governance_gate(
        metrics=good_metrics,
        reproducibility=good_repro,
        human_approved=False,
    )
    assert blocked_human.passed is False
    assert blocked_human.human_approved is False

    # Low tool accuracy -> blocked even with human approval
    low_metrics = {**good_metrics, "tool_accuracy": 0.50}
    blocked_metric = evaluate_governance_gate(
        metrics=low_metrics,
        reproducibility=good_repro,
        human_approved=True,
        approved_by="Aymane",
    )
    assert blocked_metric.passed is False
    assert blocked_metric.thresholds_ok is False

    # Privacy violation -> blocked
    blocked_privacy = evaluate_governance_gate(
        metrics=good_metrics,
        reproducibility=good_repro,
        privacy_flags={"personal_data_logged": True, "prompts_logged": False, "responses_logged": False},
        human_approved=True,
        approved_by="Aymane",
    )
    assert blocked_privacy.passed is False
    assert blocked_privacy.security_privacy_ok is False

    # All gates satisfied -> passed
    ok = evaluate_governance_gate(
        metrics=good_metrics,
        reproducibility=good_repro,
        human_approved=True,
        approved_by="Aymane",
        thresholds=GovernanceThresholds(),
    )
    assert ok.passed is True
    assert ok.approved_by == "Aymane"


def test_registry_register_promote_block_and_rollback(tmp_path: Path):
    aliases: dict[str, str] = {}
    client = MagicMock()
    client.create_model_version.side_effect = [
        SimpleNamespace(version="1"),
        SimpleNamespace(version="2"),
    ]

    def _set_alias(name, alias, version):
        aliases[alias] = str(version)

    def _get_by_alias(name, alias):
        if alias not in aliases:
            raise KeyError(alias)
        return SimpleNamespace(version=aliases[alias])

    client.set_registered_model_alias.side_effect = _set_alias
    client.get_model_version_by_alias.side_effect = _get_by_alias

    reg = ModelRegistryManager(manifests_dir=tmp_path, client=client)
    manifest = ModelManifest(
        registered_name="talentflow-llama31-8b",
        model_version_tag="v3_threads6",
        module="llm",
        model_identifier="llama3.1:8b",
        ollama_digest="46e0c10c039e",
        quantization_level="Q4_K_M",
        parameter_size="8.0B",
        git_commit="abc123",
        dataset_sha256="a" * 64,
        evaluation_run_id="run_1",
        metrics_summary={"normalized_exact_match_rate": 0.9857},
    )

    r1 = reg.register_candidate(manifest)
    assert r1["registered"] is True
    assert r1["version"] == "1"
    assert aliases["candidate"] == "1"
    assert Path(r1["manifest_path"]).exists()

    # Promotion without governance must fail
    with pytest.raises(PermissionError):
        reg.promote("talentflow-llama31-8b", "1", "deployed", governance=None)

    gov_ok = evaluate_governance_gate(
        metrics={"tool_accuracy": 1.0, "normalized_exact_match_rate": 0.98, "validation_error_rate": 0.0},
        reproducibility={"mlflow_run_id": "run_1", "git_commit": "abc", "dataset_sha256": "a" * 64},
        human_approved=True,
        approved_by="Aymane",
    )
    reg.promote("talentflow-llama31-8b", "1", "validated", governance=gov_ok)
    reg.promote("talentflow-llama31-8b", "1", "deployed", governance=gov_ok)
    assert aliases["deployed"] == "1"

    # Register v2 and deploy it -> v1 becomes previous_deployed
    r2 = reg.register_candidate(manifest.model_copy(update={"model_version_tag": "v4"}))
    assert r2["version"] == "2"
    reg.promote("talentflow-llama31-8b", "2", "deployed", governance=gov_ok)
    assert aliases["deployed"] == "2"
    assert aliases["previous_deployed"] == "1"

    # Rollback restores v1 to deployed and archives v2
    rb = reg.rollback("talentflow-llama31-8b")
    assert rb["deployed_version"] == "1"
    assert rb["archived_version"] == "2"
    assert aliases["deployed"] == "1"
    assert aliases["archived"] == "2"


def test_monitoring_separates_layers_and_reports_insufficient_drift_data():
    rep = evaluate_monitoring_snapshot(
        services={"ollama": True, "postgres": True, "mlflow": False},
        adapter_statuses={"get_job": "connected", "analyze_cv": "unavailable"},
        technical_metrics={"average_latency_seconds": 35.0, "timeout_count": 0},
        ai_quality_metrics={"tool_accuracy": 0.875, "validation_error_rate": 0.0},
        business_sample_count=12,
        thresholds=MonitoringThresholds(),
    )
    assert rep.overall_status == "degraded"
    assert rep.business_evaluation["drift_detection_status"] == "insufficient_data"
    assert any(a.layer == "technical" and a.metric == "service_mlflow" for a in rep.alerts)


def test_privacy_audit_detects_leaks_and_confirms_reports_clean(tmp_path: Path):
    dirty = tmp_path / "leak.json"
    dirty.write_text('{"email": "john.doe@example.com"}', encoding="utf-8")
    res_dirty = audit_directory_for_pii_and_secrets(tmp_path)
    assert res_dirty["clean"] is False
    assert res_dirty["findings"][0]["rule"] == "email"

    # Audit actual saved reports/c5 directory
    res_real = audit_directory_for_pii_and_secrets(mlops_config.reports_dir)
    assert res_real["clean"] is True
