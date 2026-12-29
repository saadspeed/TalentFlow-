
"""MLflow experiment tracking for TalentFlow AI."""

import hashlib
import math
import subprocess
from functools import lru_cache

import mlflow
from mlflow.tracking import MlflowClient

from mlops.config import config, ROOT_DIR
from src.assistant.config import config as assistant_config


class TrackingManager:
    """Manage privacy-aware MLflow experiment tracking."""

    ALLOWED_METRICS = {
        "latency_seconds",
        "input_tokens",
        "output_tokens",
        "tokens_per_second",
        "tool_call_accuracy",
        "task_success_rate",
        "hallucination_rate",
        "error_rate",
        "total_scenarios",
    }

    def __init__(self):
        self.config = config
        self.client = MlflowClient(
            tracking_uri=config.tracking_uri
        )

    def health_check(self) -> dict:
        """Check the MLflow server connection."""

        try:
            experiments = self.client.search_experiments()

            return {
                "status": "ready",
                "mlflow_available": True,
                "experiment_count": len(experiments),
            }

        except Exception as exc:
            return {
                "status": "unavailable",
                "mlflow_available": False,
                "error_type": type(exc).__name__,
            }

    @staticmethod
    def get_git_version() -> str:
        """Return the current Git commit."""

        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT_DIR,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()

        except (OSError, subprocess.SubprocessError):
            return "unknown"

    @staticmethod
    def is_git_dirty() -> bool:
        """Check whether the working tree contains changes."""

        result = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT_DIR,
            text=True,
            timeout=5,
        )

        return bool(result.strip())

    @staticmethod
    def get_dataset_hash(split: str) -> str:
        """Identify the exact benchmark dataset version."""

        datasets = {
            "development": config.development_dataset,
            "test": config.test_dataset,
        }

        if split not in datasets:
            raise ValueError("Invalid benchmark split.")

        return hashlib.sha256(
            datasets[split].read_bytes()
        ).hexdigest()

    def get_model_parameters(self) -> dict:
        """Return approved model parameters only."""

        return {
            "model_name": assistant_config.model_name,
            "temperature": assistant_config.temperature,
            "num_ctx": assistant_config.num_ctx,
            "num_predict": assistant_config.num_predict,
            "num_thread": assistant_config.num_thread,
            "seed": assistant_config.seed,
            "timeout": assistant_config.timeout,
            "keep_alive": assistant_config.keep_alive,
            "benchmark_version": config.benchmark_version,
            "git_commit": self.get_git_version(),
            "git_dirty": self.is_git_dirty(),
        }

    def validate_metrics(self, metrics: dict) -> dict:
        """Accept only approved numeric metrics."""

        validated = {}

        for name, value in metrics.items():

            if name not in self.ALLOWED_METRICS:
                raise ValueError(
                    f"Unsupported metric: {name}"
                )

            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise TypeError(
                    f"Metric {name} must be numeric."
                )

            value = float(value)

            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"Invalid metric value: {name}"
                )

            if name in {
                "tool_call_accuracy",
                "task_success_rate",
                "hallucination_rate",
                "error_rate",
            } and value > 1:
                raise ValueError(
                    f"Metric {name} must be between 0 and 1."
                )

            validated[name] = value

        return validated

    def log_llm_run(
        self,
        metrics: dict,
        split: str | None = None,
    ) -> str | None:
        """Record an LLM run without personal content."""

        if not config.tracking_enabled:
            return None

        validated = self.validate_metrics(metrics)
        parameters = self.get_model_parameters()

        if split is not None:
            parameters["dataset_split"] = split
            parameters["dataset_sha256"] = (
                self.get_dataset_hash(split)
            )

        mlflow.set_tracking_uri(config.tracking_uri)

        experiment = mlflow.set_experiment(
            config.llm_experiment
        )

        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name="llm-evaluation",
        ) as run:

            mlflow.log_params(parameters)
            mlflow.log_metrics(validated)

            mlflow.set_tags({
                "project": config.project_name,
                "component": "C5-LLM",
                "environment": config.environment,
                "personal_data_logged": "false",
                "prompts_logged": "false",
                "responses_logged": "false",
            })

            return run.info.run_id


@lru_cache(maxsize=1)
def get_tracking_manager() -> TrackingManager:
    """Return a shared tracking manager."""

    return TrackingManager()

"""MLflow experiment tracking for TalentFlow AI."""

import hashlib
import math
import os
import subprocess
from functools import lru_cache

# Limit HTTP retries when MLflow is unavailable.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

import mlflow
from mlflow.tracking import MlflowClient

from mlops.config import config, ROOT_DIR
from src.assistant.config import config as assistant_config


class TrackingManager:
    """Manage privacy-aware MLflow experiment tracking."""

    ALLOWED_METRICS = {
        "latency_seconds",
        "input_tokens",
        "output_tokens",
        "tokens_per_second",
        "tool_call_accuracy",
        "task_success_rate",
        "hallucination_rate",
        "error_rate",
        "total_scenarios",
    }

    RATE_METRICS = {
        "tool_call_accuracy",
        "task_success_rate",
        "hallucination_rate",
        "error_rate",
    }

    def __init__(self):
        self.config = config
        self.client = MlflowClient(
            tracking_uri=config.tracking_uri
        )

    def health_check(self) -> dict:
        """Check the MLflow server connection."""

        try:
            experiments = self.client.search_experiments()

            return {
                "status": "ready",
                "mlflow_available": True,
                "experiment_count": len(experiments),
            }

        except Exception as exc:
            return {
                "status": "unavailable",
                "mlflow_available": False,
                "error_type": type(exc).__name__,
            }

    @staticmethod
    def get_git_version() -> str:
        """Return the current Git commit."""

        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT_DIR,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()

        except (OSError, subprocess.SubprocessError):
            return "unknown"

    @staticmethod
    def is_git_dirty() -> bool | str:
        """Check whether the working tree contains changes."""

        try:
            result = subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=ROOT_DIR,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )

            return bool(result.strip())

        except (OSError, subprocess.SubprocessError):
            return "unknown"

    @staticmethod
    def get_dataset_hash(split: str) -> str:
        """Identify the exact benchmark dataset version."""

        datasets = {
            "development": config.development_dataset,
            "test": config.test_dataset,
        }

        if split not in datasets:
            raise ValueError("Invalid benchmark split.")

        return hashlib.sha256(
            datasets[split].read_bytes()
        ).hexdigest()

    def get_model_parameters(self) -> dict:
        """Return approved model parameters only."""

        return {
            "model_name": assistant_config.model_name,
            "temperature": assistant_config.temperature,
            "num_ctx": assistant_config.num_ctx,
            "num_predict": assistant_config.num_predict,
            "num_thread": assistant_config.num_thread,
            "seed": assistant_config.seed,
            "timeout": assistant_config.timeout,
            "keep_alive": assistant_config.keep_alive,
            "benchmark_version": config.benchmark_version,
            "git_commit": self.get_git_version(),
            "git_dirty": self.is_git_dirty(),
        }

    def validate_metrics(self, metrics: dict) -> dict:
        """Accept only approved numeric metrics."""

        if not isinstance(metrics, dict):
            raise TypeError("Metrics must be a dictionary.")

        if not metrics:
            raise ValueError("Metrics cannot be empty.")

        validated = {}

        for name, value in metrics.items():

            if name not in self.ALLOWED_METRICS:
                raise ValueError(
                    "Unsupported metric."
                )

            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise TypeError(
                    f"Metric {name} must be numeric."
                )

            value = float(value)

            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"Invalid metric value: {name}"
                )

            if name in self.RATE_METRICS and value > 1:
                raise ValueError(
                    f"Metric {name} must be between 0 and 1."
                )

            validated[name] = value

        return validated

    def log_llm_run(
        self,
        metrics: dict,
        split: str | None = None,
    ) -> str | None:
        """Record an LLM run without personal content."""

        if not config.tracking_enabled:
            return None

        validated = self.validate_metrics(metrics)
        parameters = self.get_model_parameters()

        if split is not None:
            parameters["dataset_split"] = split
            parameters["dataset_sha256"] = (
                self.get_dataset_hash(split)
            )

        mlflow.set_tracking_uri(config.tracking_uri)

        experiment = mlflow.set_experiment(
            config.llm_experiment
        )

        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name="llm-evaluation",
        ) as run:

            mlflow.log_params(parameters)
            mlflow.log_metrics(validated)

            mlflow.set_tags({
                "project": config.project_name,
                "component": "C5-LLM",
                "environment": config.environment,
                "personal_data_logged": "false",
                "prompts_logged": "false",
                "responses_logged": "false",
            })

            return run.info.run_id


@lru_cache(maxsize=1)
def get_tracking_manager() -> TrackingManager:
    """Return a shared tracking manager."""

    return TrackingManager()
