
"""Centralized MLOps configuration for TalentFlow AI."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class MLOpsConfig:

    # Project
    project_name: str = "TalentFlow AI"
    environment: str = "development"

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
    benchmark_version: str = "2.0"

    benchmark_dir: Path = (
        ROOT_DIR / "mlops" / "benchmarks"
    )

    datasets_dir: Path = (
        ROOT_DIR / "mlops" / "benchmarks" / "datasets"
    )

    development_dataset: Path = (
        ROOT_DIR / "mlops" / "benchmarks"
        / "datasets" / "development.json"
    )

    test_dataset: Path = (
        ROOT_DIR / "mlops" / "benchmarks"
        / "datasets" / "test.json"
    )

    results_dir: Path = (
        ROOT_DIR / "mlops" / "benchmarks" / "results"
    )

    reports_dir: Path = ROOT_DIR / "reports" / "c5"

    # Reproducibility
    random_seed: int = 42

    # Privacy
    log_prompts: bool = False
    log_responses: bool = False
    log_personal_data: bool = False

    # Tracking
    tracking_enabled: bool = True


config = MLOpsConfig()
