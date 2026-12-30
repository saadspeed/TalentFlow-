"""Privacy-aware MLflow experiment tracking for TalentFlow AI."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
import os
import subprocess
from typing import Any

# Limit HTTP retries when MLflow is unavailable.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

import mlflow
from mlflow.tracking import MlflowClient

from mlops.config import ROOT_DIR, config
from src.assistant.config import AssistantConfig, config as assistant_config


class TrackingManager:
    """Manage privacy-aware MLflow experiment tracking."""

    ALLOWED_METRICS = {
        # Legacy / smoke test metrics (preserved for backward compatibility)
        "latency_seconds",
        "input_tokens",
        "output_tokens",
        "tokens_per_second",
        "tool_call_accuracy",
        "task_success_rate",
        "hallucination_rate",
        "error_rate",
        "total_scenarios",
        # Phase 3 benchmark tool-calling metrics
        "tool_scenarios",
        "no_tool_scenarios",
        "tool_accuracy",
        "raw_arguments_accuracy",
        "normalized_arguments_accuracy",
        "raw_exact_match_rate",
        "normalized_exact_match_rate",
        "no_tool_accuracy",
        "multi_tool_accuracy",
        "memory_accuracy",
        "validation_error_rate",
        "validation_error_count",
        # Phase 3 security & quality heuristic metrics
        "security_no_tool_rate",
        "security_heuristic_pass_rate",
        "unavailable_tool_honesty_rate",
        "manual_review_count",
        # Phase 3 performance & reliability metrics
        "average_latency_seconds",
        "median_latency_seconds",
        "p95_latency_seconds",
        "total_input_tokens",
        "total_output_tokens",
        "timeout_count",
        "failure_count",
        "campaign_duration_seconds",
        "ram_peak_mb",
        # Phase 4 LangGraph agent observability metrics
        "agent_latency_seconds",
        "agent_tool_calls_count",
        "agent_error_count",
        "agent_unavailable_tool_count",
        "agent_validation_error_count",
        "agent_blocked_count",
        "agent_inference_count",
        # Phase 7 FastAPI & memory observability metrics
        "api_response_time_seconds",
        "agent_timeout_count",
        "agent_service_failure_count",
        "agent_memory_used",
    }

    RATE_METRICS = {
        "tool_call_accuracy",
        "task_success_rate",
        "hallucination_rate",
        "error_rate",
        "tool_accuracy",
        "raw_arguments_accuracy",
        "normalized_arguments_accuracy",
        "raw_exact_match_rate",
        "normalized_exact_match_rate",
        "no_tool_accuracy",
        "multi_tool_accuracy",
        "memory_accuracy",
        "validation_error_rate",
        "security_no_tool_rate",
        "security_heuristic_pass_rate",
        "unavailable_tool_honesty_rate",
    }

    ALLOWED_EXTRA_PARAMS = {
        "config_label",
        "prompt_profile",
        "sampling_mode",
        "scenario_limit",
        "scenario_ids",
        "sampling_seed",
        "model_digest",
        "model_family",
        "model_parameter_size",
        "model_quantization",
        "model_size_mb",
    }

    def __init__(self, tracking_uri: str | None = None) -> None:
        self.config = config
        self.tracking_uri = tracking_uri or config.tracking_uri
        self.client = MlflowClient(tracking_uri=self.tracking_uri)

    def health_check(self) -> dict[str, Any]:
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
        return hashlib.sha256(datasets[split].read_bytes()).hexdigest()

    def get_model_parameters(
        self,
        model_name: str | None = None,
        model_config: AssistantConfig | None = None,
        model_info: dict[str, Any] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return approved non-sensitive model and campaign parameters only."""
        cfg = model_config or assistant_config
        effective_model = model_name or cfg.model_name

        params: dict[str, Any] = {
            "model_name": effective_model,
            "temperature": cfg.temperature,
            "num_ctx": cfg.num_ctx,
            "num_predict": cfg.num_predict,
            "num_thread": cfg.num_thread,
            "seed": cfg.seed,
            "timeout": cfg.timeout,
            "keep_alive": cfg.keep_alive,
            "benchmark_version": config.benchmark_version,
            "git_commit": self.get_git_version(),
            "git_dirty": self.is_git_dirty(),
        }

        if model_info:
            if model_info.get("digest"):
                params["model_digest"] = str(model_info["digest"])[:64]
            if model_info.get("family"):
                params["model_family"] = str(model_info["family"])
            if model_info.get("parameter_size"):
                params["model_parameter_size"] = str(model_info["parameter_size"])
            if model_info.get("quantization_level"):
                params["model_quantization"] = str(model_info["quantization_level"])
            size_bytes = model_info.get("size_bytes")
            if isinstance(size_bytes, (int, float)) and size_bytes > 0:
                params["model_size_mb"] = round(size_bytes / (1024 * 1024), 1)

        if extra_params:
            for key, value in extra_params.items():
                if key not in self.ALLOWED_EXTRA_PARAMS:
                    raise ValueError(f"Unsupported tracking parameter: {key}")
                params[key] = str(value)[:500]

        return params

    def validate_metrics(self, metrics: dict[str, Any]) -> dict[str, float]:
        """Accept only approved numeric metrics."""
        if not isinstance(metrics, dict):
            raise TypeError("Metrics must be a dictionary.")

        if not metrics:
            raise ValueError("Metrics cannot be empty.")

        validated: dict[str, float] = {}
        for name, value in metrics.items():
            if name not in self.ALLOWED_METRICS:
                raise ValueError(f"Unsupported metric: {name}")

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"Metric {name} must be numeric.")

            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0:
                raise ValueError(f"Invalid metric value: {name}")

            if name in self.RATE_METRICS and numeric > 1:
                raise ValueError(f"Metric {name} must be between 0 and 1.")

            validated[name] = numeric

        return validated

    def log_llm_run(
        self,
        metrics: dict[str, Any],
        split: str | None = None,
        model_name: str | None = None,
        model_config: AssistantConfig | None = None,
        model_info: dict[str, Any] | None = None,
        extra_params: dict[str, Any] | None = None,
        run_name: str = "llm-evaluation",
    ) -> str | None:
        """Record an LLM evaluation run without any personal content."""
        if not config.tracking_enabled:
            return None

        validated = self.validate_metrics(metrics)
        parameters = self.get_model_parameters(
            model_name=model_name,
            model_config=model_config,
            model_info=model_info,
            extra_params=extra_params,
        )

        if split is not None:
            parameters["dataset_split"] = split
            parameters["dataset_sha256"] = self.get_dataset_hash(split)

        mlflow.set_tracking_uri(self.tracking_uri)
        experiment = mlflow.set_experiment(config.llm_experiment)

        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name=run_name,
        ) as run:
            mlflow.log_params(parameters)
            mlflow.log_metrics(validated)
            mlflow.set_tags(
                {
                    "project": config.project_name,
                    "component": "C5-LLM",
                    "environment": config.environment,
                    "personal_data_logged": "false",
                    "prompts_logged": "false",
                    "responses_logged": "false",
                }
            )
            return run.info.run_id

    def log_benchmark_run(
        self,
        metrics: dict[str, Any],
        split: str,
        model_name: str,
        model_config: AssistantConfig | None = None,
        model_info: dict[str, Any] | None = None,
        extra_params: dict[str, Any] | None = None,
        run_name: str | None = None,
    ) -> dict[str, Any]:
        """Log a benchmark run safely, returning a structured status if MLflow is down."""
        filtered_metrics = {
            k: v
            for k, v in metrics.items()
            if k in self.ALLOWED_METRICS and v is not None
        }
        try:
            run_id = self.log_llm_run(
                metrics=filtered_metrics,
                split=split,
                model_name=model_name,
                model_config=model_config,
                model_info=model_info,
                extra_params=extra_params,
                run_name=run_name or f"benchmark-{model_name}-{split}",
            )
            if run_id is None:
                return {"tracked": False, "run_id": None, "error": "tracking_disabled"}
            return {"tracked": True, "run_id": run_id, "error": None}
        except Exception as exc:
            return {
                "tracked": False,
                "run_id": None,
                "error": f"{type(exc).__name__}: {exc}",
            }


    def log_agent_run(
        self,
        metrics: dict[str, Any],
        model_name: str,
        model_config: AssistantConfig | None = None,
        status_label: str = "completed",
    ) -> dict[str, Any]:
        """Log privacy-safe LangGraph agent metrics without ever blocking execution."""
        if not config.tracking_enabled:
            return {"tracked": False, "run_id": None, "error": "tracking_disabled"}

        filtered = {
            k: v
            for k, v in metrics.items()
            if k in self.ALLOWED_METRICS and v is not None
        }
        try:
            validated = self.validate_metrics(filtered)
            parameters = self.get_model_parameters(
                model_name=model_name,
                model_config=model_config,
            )
            mlflow.set_tracking_uri(self.tracking_uri)
            experiment = mlflow.set_experiment(config.agent_experiment)
            with mlflow.start_run(
                experiment_id=experiment.experiment_id,
                run_name=f"agent-{model_name}-{status_label}",
            ) as run:
                mlflow.log_params(parameters)
                mlflow.log_metrics(validated)
                mlflow.set_tags(
                    {
                        "project": config.project_name,
                        "component": "C5-Agent",
                        "environment": config.environment,
                        "agent_status": status_label,
                        "personal_data_logged": "false",
                        "prompts_logged": "false",
                        "responses_logged": "false",
                    }
                )
                return {"tracked": True, "run_id": run.info.run_id, "error": None}
        except Exception as exc:
            return {
                "tracked": False,
                "run_id": None,
                "error": f"{type(exc).__name__}: {exc}",
            }


@lru_cache(maxsize=1)
def get_tracking_manager() -> TrackingManager:
    """Return a shared tracking manager."""
    return TrackingManager()
