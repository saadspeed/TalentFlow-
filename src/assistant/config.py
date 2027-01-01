"""Centralized portable configuration for TalentFlow AI Assistant.

All connection URLs and runtime parameters can be overridden through
environment variables so the same code works on Windows development setups
and inside Linux Docker containers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AssistantConfig:
    """Configuration of the local or remote LLM and AI assistant."""

    app_name: str = "TalentFlow AI"
    app_version: str = "0.2.0"

    # LLM configuration
    model_name: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "llama3.1:8b")
    )
    base_url: str = field(
        default_factory=lambda: os.getenv(
            "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
        )
    )

    # Generation parameters (frozen from Phase 3 Llama 3.1 8B optimization)
    temperature: float = field(
        default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.0)
    )
    num_ctx: int = field(
        default_factory=lambda: _env_int("LLM_NUM_CTX", 2048)
    )
    num_predict: int = field(
        default_factory=lambda: _env_int("LLM_NUM_PREDICT", 256)
    )
    seed: int = field(
        default_factory=lambda: _env_int("LLM_SEED", 42)
    )

    # Hardware and execution
    num_thread: int = field(
        default_factory=lambda: _env_int("LLM_NUM_THREAD", 6)
    )
    timeout: float = field(
        default_factory=lambda: _env_float("LLM_TIMEOUT", 180.0)
    )
    keep_alive: str = field(
        default_factory=lambda: os.getenv("LLM_KEEP_ALIVE", "15m")
    )

    # Assistant configuration
    default_language: str = field(
        default_factory=lambda: os.getenv("ASSISTANT_DEFAULT_LANGUAGE", "fr")
    )
    max_tool_calls: int = field(
        default_factory=lambda: _env_int("ASSISTANT_MAX_TOOL_CALLS", 5)
    )
    max_history_messages: int = field(
        default_factory=lambda: _env_int("ASSISTANT_MAX_HISTORY_MESSAGES", 10)
    )

    # Teammate HTTP business adapter configuration (no hardcoded URLs)
    internal_api_url: str = field(
        default_factory=lambda: os.getenv("TALENTFLOW_INTERNAL_API_URL", "").strip()
    )
    enabled_http_tools: str = field(
        default_factory=lambda: os.getenv("TALENTFLOW_ENABLED_HTTP_TOOLS", "").strip()
    )
    http_adapter_timeout: float = field(
        default_factory=lambda: _env_float("TALENTFLOW_HTTP_TIMEOUT", 30.0)
    )
    http_probe_timeout: float = field(
        default_factory=lambda: _env_float("TALENTFLOW_HTTP_PROBE_TIMEOUT", 2.0)
    )

    # Security & privacy
    debug: bool = field(
        default_factory=lambda: _env_bool("ASSISTANT_DEBUG", False)
    )
    log_personal_data: bool = False

    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        if not self.model_name.strip():
            raise ValueError("Model name cannot be empty.")

        if not self.base_url.strip():
            raise ValueError("Ollama base URL cannot be empty.")

        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("Invalid temperature.")

        if self.num_ctx <= 0:
            raise ValueError("Context window must be positive.")

        if not 0 < self.num_predict < self.num_ctx:
            raise ValueError("Invalid maximum output tokens.")

        if self.timeout <= 0:
            raise ValueError("Timeout must be positive.")

        if self.num_thread <= 0:
            raise ValueError("Thread count must be positive.")

        if self.max_tool_calls <= 0:
            raise ValueError("Invalid maximum tool calls.")

        if self.max_history_messages <= 0:
            raise ValueError("Invalid history limit.")

        if self.http_adapter_timeout <= 0:
            raise ValueError("HTTP adapter timeout must be positive.")

        if self.http_probe_timeout <= 0:
            raise ValueError("HTTP probe timeout must be positive.")

        if self.log_personal_data:
            raise ValueError("Logging personal data is forbidden by policy.")

    def with_overrides(self, **kwargs: Any) -> AssistantConfig:
        """Return a validated copy of this configuration with overridden fields."""
        clean = {k: v for k, v in kwargs.items() if v is not None}
        return replace(self, **clean)


# Shared default configuration instance
config = AssistantConfig()
