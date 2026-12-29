
"""LLM manager for TalentFlow AI Assistant."""

from functools import lru_cache
from time import perf_counter
from typing import Any

import httpx
from langchain_ollama import ChatOllama
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from src.assistant.config import config


class LLMManager:
    """Manage communication with the local Ollama model."""

    def __init__(self) -> None:
        self.model_name = config.model_name
        self.base_url = config.base_url.rstrip("/")

        self.llm = ChatOllama(
            model=self.model_name,
            base_url=self.base_url,
            temperature=config.temperature,
            num_ctx=config.num_ctx,
            num_predict=config.num_predict,
            num_thread=config.num_thread,
            seed=config.seed,
            keep_alive=config.keep_alive,
            client_kwargs={
                "timeout": config.timeout
            },
        )

    def health_check(self) -> dict[str, Any]:
        """Check Ollama availability and model installation."""

        try:
            response = httpx.get(
                f"{self.base_url}/api/tags",
                timeout=10.0,
            )
            response.raise_for_status()

            models = response.json().get("models", [])

            available_models = [
                model["name"] for model in models
            ]

            installed = self.model_name in available_models

            return {
                "status": "ready" if installed else "model_missing",
                "ollama_available": True,
                "model": self.model_name,
                "model_installed": installed,
            }

        except (httpx.HTTPError, ValueError, KeyError):
            return {
                "status": "error",
                "ollama_available": False,
                "model": self.model_name,
                "model_installed": None,
            }

    def get_model(self) -> ChatOllama:
        """Return the model for agent and tool integration."""

        return self.llm

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Generate a response and collect execution metrics."""

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        messages = []

        if system_prompt:
            messages.append(
                SystemMessage(content=system_prompt)
            )

        messages.append(
            HumanMessage(content=prompt)
        )

        start_time = perf_counter()

        response = self.llm.invoke(messages)

        latency = perf_counter() - start_time

        metadata = response.response_metadata or {}
        usage = response.usage_metadata or {}

        output_tokens = usage.get(
            "output_tokens",
            metadata.get("eval_count", 0),
        )

        eval_duration = metadata.get(
            "eval_duration", 0
        ) or 0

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
            ),
            "output_tokens": output_tokens,
            "tokens_per_second": (
                round(tokens_per_second, 2)
                if tokens_per_second is not None
                else None
            ),
        }


@lru_cache(maxsize=1)
def get_llm_manager() -> LLMManager:
    """Return a shared LLM manager instance."""

    return LLMManager()
