"""Unit tests for portable AssistantConfig and multi-model LLMManager."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.assistant.config import AssistantConfig
from src.assistant.llm import LLMManager, get_llm_manager


def test_config_docker_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434")
    monkeypatch.setenv("LLM_TIMEOUT", "240.0")
    monkeypatch.setenv("LLM_NUM_CTX", "2048")
    monkeypatch.setenv("LLM_NUM_PREDICT", "512")

    cfg = AssistantConfig()
    assert cfg.model_name == "qwen2.5:7b"
    assert cfg.base_url == "http://ollama:11434"
    assert cfg.timeout == 240.0
    assert cfg.num_ctx == 2048
    assert cfg.num_predict == 512


def test_config_forbids_personal_data_logging():
    with pytest.raises(ValueError, match="personal data"):
        AssistantConfig(log_personal_data=True)


def test_config_with_overrides_returns_new_instance():
    base = AssistantConfig(model_name="llama3.1:8b", base_url="http://127.0.0.1:11434")
    alt = base.with_overrides(model_name="qwen2.5:7b", base_url="http://ollama:11434")
    assert base.model_name == "llama3.1:8b"
    assert alt.model_name == "qwen2.5:7b"
    assert alt.base_url == "http://ollama:11434"


def test_llm_manager_multi_model_distinct_instances():
    with patch("src.assistant.llm.ChatOllama") as mock_chat:
        m1 = get_llm_manager(model_name="llama3.1:8b")
        m2 = get_llm_manager(model_name="qwen2.5:7b")
        assert m1 is not m2
        assert m1.model_name == "llama3.1:8b"
        assert m2.model_name == "qwen2.5:7b"
        assert mock_chat.call_count >= 2


def test_llm_health_check_ready_and_missing():
    fake_resp = MagicMock()
    fake_resp.json.return_value = {
        "models": [
            {
                "name": "llama3.1:8b",
                "digest": "sha256:abc123",
                "size": 4_900_000_000,
                "details": {
                    "family": "llama",
                    "parameter_size": "8.0B",
                    "quantization_level": "Q4_K_M",
                },
            }
        ]
    }
    fake_resp.raise_for_status.return_value = None

    with patch("src.assistant.llm.ChatOllama"), patch(
        "src.assistant.llm.httpx.get", return_value=fake_resp
    ):
        ready_mgr = LLMManager(model_name="llama3.1:8b")
        status = ready_mgr.health_check()
        assert status["status"] == "ready"
        assert status["model_installed"] is True
        assert status["digest"] == "sha256:abc123"

        info = ready_mgr.get_model_info()
        assert info["quantization_level"] == "Q4_K_M"
        assert info["parameter_size"] == "8.0B"

        missing_mgr = LLMManager(model_name="qwen2.5:7b")
        missing = missing_mgr.health_check()
        assert missing["status"] == "model_missing"
        assert missing["model_installed"] is False


def test_llm_health_check_unavailable():
    with patch("src.assistant.llm.ChatOllama"), patch(
        "src.assistant.llm.httpx.get",
        side_effect=httpx.ConnectError("Connection refused"),
    ):
        mgr = LLMManager(model_name="llama3.1:8b")
        status = mgr.health_check()
        assert status["status"] == "error"
        assert status["ollama_available"] is False


def test_llm_generate_collects_metrics_and_rejects_empty():
    fake_ai = MagicMock()
    fake_ai.content = "Réponse test."
    fake_ai.usage_metadata = {"input_tokens": 20, "output_tokens": 10}
    fake_ai.response_metadata = {"eval_duration": 2_000_000_000}

    with patch("src.assistant.llm.ChatOllama") as mock_chat:
        mock_chat.return_value.invoke.return_value = fake_ai
        mgr = LLMManager(model_name="llama3.1:8b")

        with pytest.raises(ValueError):
            mgr.generate("   ")

        out = mgr.generate("Bonjour", system_prompt="Assistant RH")
        assert out["model"] == "llama3.1:8b"
        assert out["answer"] == "Réponse test."
        assert out["input_tokens"] == 20
        assert out["output_tokens"] == 10
        assert out["tokens_per_second"] == 5.0
