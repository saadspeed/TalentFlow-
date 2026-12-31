"""Multi-model LLM manager for TalentFlow AI Assistant."""

from __future__ import annotations

from functools import lru_cache
from time import perf_counter
from typing import Any

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.assistant.config import AssistantConfig, config as default_config


class LLMManager:
    """Manage communication with a configured local or remote Ollama model."""

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        config_override: AssistantConfig | None = None,
    ) -> None:
        base_cfg = config_override or default_config
        self.config = base_cfg.with_overrides(
            model_name=model_name,
            base_url=base_url,
        )
        self.model_name = self.config.model_name
        self.base_url = self.config.base_url.rstrip("/")

        self.llm = ChatOllama(
            model=self.model_name,
            base_url=self.base_url,
            temperature=self.config.temperature,
            num_ctx=self.config.num_ctx,
            num_predict=self.config.num_predict,
            num_thread=self.config.num_thread,
            seed=self.config.seed,
            keep_alive=self.config.keep_alive,
            client_kwargs={"timeout": self.config.timeout},
        )

    def _find_model_entry(self, models: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Match exact model tag or default ':latest' alias in Ollama /api/tags."""
        for model in models:
            name = model.get("name", "")
            if name == self.model_name or (
                ":" not in self.model_name and name == f"{self.model_name}:latest"
            ):
                return model
        return None

    def health_check(self) -> dict[str, Any]:
        """Check Ollama availability and target model installation."""
        try:
            response = httpx.get(
                f"{self.base_url}/api/tags",
                timeout=10.0,
            )
            response.raise_for_status()
            models = response.json().get("models", [])
            matched = self._find_model_entry(models)
            installed = matched is not None

            return {
                "status": "ready" if installed else "model_missing",
                "ollama_available": True,
                "model": self.model_name,
                "model_installed": installed,
                "digest": matched.get("digest") if matched else None,
            }

        except (httpx.HTTPError, ValueError, KeyError) as exc:
            return {
                "status": "error",
                "ollama_available": False,
                "model": self.model_name,
                "model_installed": None,
                "error_type": type(exc).__name__,
            }

    def get_model_info(self) -> dict[str, Any]:
        """Retrieve model metadata (digest, size, parameter size, quantization)."""
        info: dict[str, Any] = {
            "model_name": self.model_name,
            "digest": "unknown",
            "size_bytes": None,
            "family": "unknown",
            "parameter_size": "unknown",
            "quantization_level": "unknown",
        }
        try:
            response = httpx.get(
                f"{self.base_url}/api/tags",
                timeout=10.0,
            )
            response.raise_for_status()
            models = response.json().get("models", [])
            matched = self._find_model_entry(models)
            if not matched:
                return info

            details = matched.get("details") or {}
            info.update(
                {
                    "digest": matched.get("digest") or "unknown",
                    "size_bytes": matched.get("size"),
                    "family": details.get("family") or "unknown",
                    "parameter_size": details.get("parameter_size") or "unknown",
                    "quantization_level": details.get("quantization_level")
                    or "unknown",
                }
            )
        except (httpx.HTTPError, ValueError, KeyError):
            pass

        return info

    def get_model(self) -> ChatOllama:
        """Return the ChatOllama instance for agent and tool integration."""
        return self.llm

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Generate a response and collect execution metrics."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))

        start_time = perf_counter()
        response = self.llm.invoke(messages)
        latency = perf_counter() - start_time

        metadata = response.response_metadata or {}
        usage = response.usage_metadata or {}

        output_tokens = usage.get(
            "output_tokens",
            metadata.get("eval_count", 0),
        ) or 0

        eval_duration = metadata.get("eval_duration", 0) or 0
        tokens_per_second = (
            output_tokens / (eval_duration / 1e9)
            if eval_duration > 0
            else None
        )

        return {
            "model": self.model_name,
            "answer": response.content,
            "latency_seconds": round(latency, 3),
            "input_tokens": usage.get(
                "input_tokens",
                metadata.get("prompt_eval_count", 0),
            )
            or 0,
            "output_tokens": output_tokens,
            "tokens_per_second": (
                round(tokens_per_second, 2)
                if tokens_per_second is not None
                else None
            ),
        }


@lru_cache(maxsize=16)
def _cached_llm_manager(
    model_name: str | None,
    base_url: str | None,
) -> LLMManager:
    return LLMManager(model_name=model_name, base_url=base_url)


def get_llm_manager(
    model_name: str | None = None,
    base_url: str | None = None,
    config_override: AssistantConfig | None = None,
) -> LLMManager:
    """Return a cached LLMManager per (model_name, base_url) or a fresh override."""
    if config_override is not None:
        return LLMManager(
            model_name=model_name,
            base_url=base_url,
            config_override=config_override,
        )
    return _cached_llm_manager(model_name, base_url)
