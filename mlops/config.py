"""Centralized portable MLOps configuration for TalentFlow AI (Module 9)."""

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
    """Portable configuration for MLflow tracking, registry, monitoring, and benchmarks."""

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

    # Canonical MLflow experiments across all TalentFlow AI modules
    search_experiment: str = "TalentFlow-Search"
    cv_experiment: str = "TalentFlow-CV-Analysis"
    matching_experiment: str = "TalentFlow-Matching"
    recommendation_experiment: str = "TalentFlow-Recommendation"
    interview_experiment: str = "TalentFlow-Interview"
    llm_experiment: str = "TalentFlow-C5-LLM"
    agent_experiment: str = "TalentFlow-C5-Agent"
    audio_experiment: str = "TalentFlow-C5-Audio"
    ocr_experiment: str = "TalentFlow-C5-OCR"
    documents_experiment: str = "TalentFlow-C5-Documents"
    hardware_experiment: str = "TalentFlow-C5-Hardware-Performance"
    feedback_experiment: str = "TalentFlow-C5-User-Feedback"

    # Benchmark & MLOps paths (relative to ROOT_DIR — Windows/Linux portable)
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
    manifests_dir: Path = ROOT_DIR / "reports" / "c5" / "manifests"

    dvc_lock_path: Path = ROOT_DIR / "dvc.lock"
    raw_dvc_path: Path = ROOT_DIR / "data" / "raw.dvc"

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

    def get_experiment_name(self, module: str) -> str:
        """Resolve canonical MLflow experiment name for a TalentFlow AI module."""
        mapping = {
            "search": self.search_experiment,
            "cv_analysis": self.cv_experiment,
            "matching": self.matching_experiment,
            "recommendation": self.recommendation_experiment,
            "interview": self.interview_experiment,
            "llm": self.llm_experiment,
            "agent": self.agent_experiment,
            "audio": self.audio_experiment,
            "ocr": self.ocr_experiment,
            "documents": self.documents_experiment,
            "hardware_performance": self.hardware_experiment,
            "feedback": self.feedback_experiment,
        }
        if module not in mapping:
            raise ValueError(
                f"Unknown module '{module}'. Supported: {sorted(mapping.keys())}"
            )
        return mapping[module]


config = MLOpsConfig()
