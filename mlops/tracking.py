"""Privacy-aware global MLflow experiment tracking for TalentFlow AI (Module 9)."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib.metadata
import math
import os
import re
import subprocess
import sys
from typing import Any

# Limit HTTP retries when MLflow is unavailable.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

import mlflow
from mlflow.tracking import MlflowClient

from mlops.config import ROOT_DIR, config
from src.assistant.config import AssistantConfig, config as assistant_config


# Proposed per-module metrics for teammates (Modules 2-6) vs actually computed C5 metrics
PROPOSED_MODULE_METRICS: dict[str, set[str]] = {
    "search": {
        "mrr_at_10",
        "ndcg_at_10",
        "recall_at_k",
        "precision_at_k",
        "latency_seconds",
        "query_count",
        "error_rate",
    },
    "cv_analysis": {
        "entity_f1",
        "skill_extraction_f1",
        "esco_mapping_accuracy",
        "parse_success_rate",
        "latency_seconds",
        "error_rate",
    },
    "matching": {
        "spearman_correlation",
        "mae",
        "rmse",
        "auc_roc",
        "f1_score",
        "latency_seconds",
        "error_rate",
    },
    "recommendation": {
        "map_at_k",
        "ndcg_at_5",
        "hit_rate_at_k",
        "diversity_score",
        "latency_seconds",
        "error_rate",
    },
    "interview": {
        "question_relevance_score",
        "rubric_completeness_score",
        "latency_seconds",
        "output_tokens",
        "error_rate",
    },
    "audio": {
        "audio_wer",
        "audio_cer",
        "audio_rtf",
        "audio_latency_seconds",
        "audio_duration_seconds",
        "audio_error_rate",
        "ram_peak_mb",
        "total_scenarios",
    },
    "ocr": {
        "ocr_wer",
        "ocr_cer",
        "ocr_latency_seconds",
        "ocr_confidence",
        "ocr_error_rate",
        "ram_peak_mb",
        "total_scenarios",
    },
    "documents": {
        "doc_extraction_latency_seconds",
        "doc_page_count",
        "doc_ocr_pages_count",
        "doc_table_count",
        "doc_size_bytes",
        "doc_char_count",
        "doc_estimated_tokens",
        "doc_truncated_ratio",
        "doc_injection_sanitized_count",
        "doc_success_rate",
    },
    "hardware_performance": {
        "latency_seconds",
        "model_load_seconds",
        "ttft_seconds",
        "tokens_per_second",
        "p50_latency_seconds",
        "p95_latency_seconds",
        "cpu_utilization_percent",
        "ram_used_percent",
        "ram_available_gb",
        "vram_free_mb",
        "timeout_count",
        "task_success_rate",
        "cpu_fallback_count",
        "error_rate",
    },
    "feedback": {
        "feedback_total_count",
        "feedback_positive_count",
        "feedback_negative_count",
        "feedback_satisfaction_rate",
        "feedback_mean_latency_seconds",
    },
}

_FORBIDDEN_PARAM_KEYS = {
    "prompt",
    "prompts",
    "response",
    "responses",
    "resume",
    "resume_text",
    "cv",
    "cv_text",
    "candidate_name",
    "email",
    "phone",
    "password",
    "secret",
    "token",
    "api_key",
    "history",
    "messages",
}


class TrackingManager:
    """Manage privacy-aware MLflow experiment tracking across all TalentFlow AI modules."""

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
        # Phase 3 benchmark tool-calling metrics (computed by C5)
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
        # Phase 3 security & quality heuristic metrics (computed by C5)
        "security_no_tool_rate",
        "security_heuristic_pass_rate",
        "unavailable_tool_honesty_rate",
        "manual_review_count",
        # Phase 3 performance & reliability metrics (computed by C5)
        "average_latency_seconds",
        "median_latency_seconds",
        "p95_latency_seconds",
        "total_input_tokens",
        "total_output_tokens",
        "timeout_count",
        "failure_count",
        "campaign_duration_seconds",
        "ram_peak_mb",
        # Phase 4 & 7 LangGraph agent & API observability metrics (computed by C5)
        "agent_latency_seconds",
        "agent_tool_calls_count",
        "agent_error_count",
        "agent_unavailable_tool_count",
        "agent_validation_error_count",
        "agent_blocked_count",
        "agent_inference_count",
        "api_response_time_seconds",
        "agent_timeout_count",
        "agent_service_failure_count",
        "agent_memory_used",
        "search_latency_seconds",
        "cv_analysis_latency_seconds",
        # Phase 10 & 11 Multimodal Audio & OCR metrics
        "audio_wer",
        "audio_cer",
        "audio_rtf",
        "audio_latency_seconds",
        "audio_duration_seconds",
        "audio_error_rate",
        "ocr_wer",
        "ocr_cer",
        "ocr_latency_seconds",
        "ocr_confidence",
        "ocr_error_rate",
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
        # Proposed teammate rate metrics (0..1)
        "mrr_at_10",
        "ndcg_at_10",
        "recall_at_k",
        "precision_at_k",
        "entity_f1",
        "skill_extraction_f1",
        "esco_mapping_accuracy",
        "parse_success_rate",
        "auc_roc",
        "f1_score",
        "map_at_k",
        "ndcg_at_5",
        "hit_rate_at_k",
        "diversity_score",
        "question_relevance_score",
        "rubric_completeness_score",
        "audio_error_rate",
        "ocr_confidence",
        "ocr_error_rate",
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
        "validation_status",
        "evaluation_date_utc",
        "dvc_raw_md5",
        "dvc_processed_md5",
        "dependency_versions",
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

    @staticmethod
    def get_dvc_versions() -> dict[str, str]:
        """Extract local DVC dataset MD5 hashes from `dvc.lock` and `data/raw.dvc`."""
        versions = {"dvc_raw_md5": "unknown", "dvc_processed_md5": "unknown"}
        try:
            if config.raw_dvc_path.exists():
                raw_text = config.raw_dvc_path.read_text(encoding="utf-8")
                m = re.search(r"md5:\s*([a-f0-9]+\.dir)", raw_text)
                if m:
                    versions["dvc_raw_md5"] = m.group(1)
            if config.dvc_lock_path.exists():
                lock_text = config.dvc_lock_path.read_text(encoding="utf-8")
                m = re.search(
                    r"path:\s*data/processed\s+hash:\s*md5\s+md5:\s*([a-f0-9]+\.dir)",
                    lock_text,
                )
                if m:
                    versions["dvc_processed_md5"] = m.group(1)
        except OSError:
            pass
        return versions

    @staticmethod
    def get_dependency_versions() -> str:
        """Return a compact, reproducible string of key installed dependency versions."""
        pkgs = (
            "mlflow",
            "dvc",
            "langgraph",
            "langchain-ollama",
            "pydantic",
            "scikit-learn",
            "pandas",
        )
        parts = [f"python={sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"]
        for pkg in pkgs:
            try:
                parts.append(f"{pkg}={importlib.metadata.version(pkg)}")
            except importlib.metadata.PackageNotFoundError:
                continue
        return ";".join(parts)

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
        dvc_versions = self.get_dvc_versions()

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
            "dvc_raw_md5": dvc_versions["dvc_raw_md5"],
            "dvc_processed_md5": dvc_versions["dvc_processed_md5"],
            "dependency_versions": self.get_dependency_versions()[:500],
            "evaluation_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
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

    def validate_metrics(
        self,
        metrics: dict[str, Any],
        allowed_override: set[str] | None = None,
    ) -> dict[str, float]:
        """Accept only approved numeric metrics."""
        if not isinstance(metrics, dict):
            raise TypeError("Metrics must be a dictionary.")

        if not metrics:
            raise ValueError("Metrics cannot be empty.")

        allowed = allowed_override if allowed_override is not None else self.ALLOWED_METRICS
        validated: dict[str, float] = {}
        for name, value in metrics.items():
            if name not in allowed:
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

    @staticmethod
    def sanitize_hyperparameters(params: dict[str, Any] | None) -> dict[str, Any]:
        """Validate teammate hyperparameters, strictly rejecting sensitive field names."""
        if not params:
            return {}
        clean: dict[str, Any] = {}
        for k, v in params.items():
            key_lower = str(k).strip().lower()
            if key_lower in _FORBIDDEN_PARAM_KEYS or any(
                bad in key_lower for bad in ("password", "secret", "token", "email", "phone", "resume", "prompt")
            ):
                raise ValueError(f"Forbidden sensitive parameter key: {k}")
            if isinstance(v, (str, int, float, bool)):
                clean[str(k)] = str(v)[:250]
            else:
                raise TypeError(f"Hyperparameter '{k}' must be scalar (str/int/float/bool).")
        return clean

    def ensure_all_experiments(self) -> dict[str, str]:
        """Ensure all 7 canonical TalentFlow AI experiments exist in MLflow."""
        mlflow.set_tracking_uri(self.tracking_uri)
        ids: dict[str, str] = {}
        for module in (
            "search",
            "cv_analysis",
            "matching",
            "recommendation",
            "interview",
            "llm",
            "agent",
            "audio",
            "ocr",
            "hardware_performance",
        ):
            exp_name = config.get_experiment_name(module)
            exp = mlflow.set_experiment(exp_name)
            ids[exp_name] = str(exp.experiment_id)
        return ids

    def log_module_experiment(
        self,
        module: str,
        model_name: str,
        model_version: str,
        metrics: dict[str, Any],
        hyperparameters: dict[str, Any] | None = None,
        dataset_version: str | None = None,
        dataset_sha256: str | None = None,
        validation_status: str = "candidate",
        run_name: str | None = None,
    ) -> dict[str, Any]:
        """Shared privacy-safe MLflow entry point for all TalentFlow AI modules (C2-C5)."""
        if not config.tracking_enabled:
            return {"tracked": False, "run_id": None, "error": "tracking_disabled"}

        if validation_status not in {"candidate", "validated", "deployed", "archived", "rejected"}:
            raise ValueError(f"Invalid validation_status: {validation_status}")

        exp_name = config.get_experiment_name(module)
        allowed = (
            PROPOSED_MODULE_METRICS[module]
            if module in PROPOSED_MODULE_METRICS
            else self.ALLOWED_METRICS
        )
        validated_metrics = self.validate_metrics(metrics, allowed_override=allowed)
        safe_hparams = self.sanitize_hyperparameters(hyperparameters)
        dvc_versions = self.get_dvc_versions()

        params: dict[str, Any] = {
            "module": module,
            "model_name": model_name,
            "model_version": model_version,
            "validation_status": validation_status,
            "git_commit": self.get_git_version(),
            "git_dirty": self.is_git_dirty(),
            "dvc_raw_md5": dvc_versions["dvc_raw_md5"],
            "dvc_processed_md5": dvc_versions["dvc_processed_md5"],
            "dependency_versions": self.get_dependency_versions()[:500],
            "evaluation_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **safe_hparams,
        }
        if dataset_version:
            params["dataset_version"] = str(dataset_version)[:120]
        if dataset_sha256:
            params["dataset_sha256"] = str(dataset_sha256)[:64]

        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            experiment = mlflow.set_experiment(exp_name)
            with mlflow.start_run(
                experiment_id=experiment.experiment_id,
                run_name=run_name or f"{module}-{model_name}-{model_version}",
            ) as run:
                mlflow.log_params(params)
                mlflow.log_metrics(validated_metrics)
                mlflow.set_tags(
                    {
                        "project": config.project_name,
                        "module": module,
                        "environment": config.environment,
                        "validation_status": validation_status,
                        "personal_data_logged": "false",
                        "prompts_logged": "false",
                        "responses_logged": "false",
                    }
                )
                return {"tracked": True, "run_id": run.info.run_id, "experiment": exp_name, "error": None}
        except Exception as exc:
            return {
                "tracked": False,
                "run_id": None,
                "experiment": exp_name,
                "error": f"{type(exc).__name__}: {exc}",
            }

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
