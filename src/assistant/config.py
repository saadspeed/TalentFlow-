
"""Centralized configuration for TalentFlow AI Assistant."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AssistantConfig:
    """Configuration of the local LLM and AI assistant."""

    app_name: str = "TalentFlow AI"
    app_version: str = "0.1.0"

    # LLM configuration
    model_name: str = field(
        default_factory=lambda: os.getenv(
            "LLM_MODEL", "llama3.1:8b"
        )
    )

    base_url: str = field(
        default_factory=lambda: os.getenv(
            "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
        )
    )

    # Generation parameters
    temperature: float = 0.1
    num_ctx: int = 4096
    num_predict: int = 1024
    seed: int = 42

    # Hardware and execution
    num_thread: int = 4
    timeout: float = 180.0
    keep_alive: str = "5m"

    # Assistant configuration
    default_language: str = "fr"
    max_tool_calls: int = 5
    max_history_messages: int = 10

    # Security
    debug: bool = False
    log_personal_data: bool = False

    def __post_init__(self) -> None:
        """Validate configuration parameters."""

        if not self.model_name.strip():
            raise ValueError("Model name cannot be empty.")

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


# Shared configuration instance
config = AssistantConfig()
