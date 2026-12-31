"""Centralized portable MLOps configuration for TalentFlow AI."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class MLOpsConfig:
    """Portable configuration for MLflow tracking and C5 benchmarks."""

    # Project
    project_name: str = "TalentFlow AI"
    environment: str = field(
        default_factory=lambda: os.getenv("MLOPS_ENVIRONMENT", "development")
    )

    # MLflow
    tracking_uri: str = field(
        default_factory=lambda: os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5000",
        )
    )

    # Experiments
    llm_experiment: str = "TalentFlow-C5-LLM"
    agent_experiment: str = "TalentFlow-C5-Agent"
    search_experiment: str = "TalentFlow-C2-Search"
    cv_experiment: str = "TalentFlow-C3-CV-Analysis"
    matching_experiment: str = "TalentFlow-C4-Matching"

    # Benchmark
    benchmark_version: str = "2.1"

    benchmark_dir: Path = ROOT_DIR / "mlops" / "benchmarks"
    datasets_dir: Path = ROOT_DIR / "mlops" / "benchmarks" / "datasets"
    development_dataset: Path = (
        ROOT_DIR / "mlops" / "benchmarks" / "datasets" / "development.json"
    )
    test_dataset: Path = (
        ROOT_DIR / "mlops" / "benchmarks" / "datasets" / "test.json"
    )

    reports_dir: Path = ROOT_DIR / "reports" / "c5"
    results_dir: Path = ROOT_DIR / "reports" / "c5" / "benchmarks"
    runs_dir: Path = ROOT_DIR / "reports" / "c5" / "benchmarks" / "runs"
    comparisons_dir: Path = (
        ROOT_DIR / "reports" / "c5" / "benchmarks" / "comparisons"
    )
    final_dir: Path = ROOT_DIR / "reports" / "c5" / "benchmarks" / "final"

    # Reproducibility
    random_seed: int = 42

    # Privacy (non-negotiable)
    log_prompts: bool = False
    log_responses: bool = False
    log_personal_data: bool = False

    # Tracking
    tracking_enabled: bool = field(
        default_factory=lambda: _env_bool("MLFLOW_TRACKING_ENABLED", True)
    )


config = MLOpsConfig()
