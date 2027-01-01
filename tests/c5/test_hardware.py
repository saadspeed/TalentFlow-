"""Unit tests for Phase 2-4 & 7 Hardware-Aware AI module (`src/hardware/`)."""

from __future__ import annotations

from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from backend.main import app
from backend.routers.assistant import get_assistant_agent
from mlops.config import config as mlops_config
from src.hardware.detector import (
    CPUInfo,
    GPUInfo,
    HardwareSnapshot,
    MemoryInfo,
    OllamaRuntimeInfo,
    _is_remote_url,
)
from src.hardware.profiles import resolve_performance_config


def _snap(
    *,
    logical: int = 8,
    physical: int = 4,
    total_gb: float = 16.0,
    available_gb: float = 8.0,
    gpus: list[GPUInfo] | None = None,
    cuda_ok: bool = False,
    ollama_split: str = "cpu_only",
    ollama_remote: bool = False,
) -> HardwareSnapshot:
    return HardwareSnapshot(
        os_name="Windows",
        os_release="10",
        architecture="AMD64",
        is_docker=False,
        cpu=CPUInfo(model="Test CPU", physical_cores=physical, logical_cores=logical, utilization_percent=20.0),
        memory=MemoryInfo(total_gb=total_gb, available_gb=available_gb, used_percent=50.0),
        gpus=gpus or [],
        torch_version="2.16.0+cpu",
        torch_cuda_available=cuda_ok,
        ollama=OllamaRuntimeInfo(
            base_url="http://remote-ollama:11434" if ollama_remote else "http://127.0.0.1:11434",
            is_remote=ollama_remote,
            reachable=True,
            version="0.40.26",
            active_model="llama3.1:8b",
            cpu_gpu_split=ollama_split,
        ),
    )


def test_cpu_only_no_gpu_selects_balanced_and_safe_timeout_chain():
    cfg = resolve_performance_config(_snap(), requested_profile="AUTO")
    assert cfg.execution_mode == "CPU_ONLY"
    assert cfg.effective_profile == "BALANCED"
    assert cfg.whisper_device == "cpu"
    assert cfg.whisper_compute_type == "int8"
    # Strict timeout hierarchy: Ollama < HTTP < Agent < Proxy
    assert cfg.interview_ollama_timeout_seconds < cfg.interview_http_timeout_seconds
    assert cfg.interview_http_timeout_seconds < cfg.agent_interview_timeout_seconds
    assert cfg.agent_interview_timeout_seconds < cfg.proxy_timeout_seconds


def test_incompatible_intel_gpu_falls_back_to_cpu_only():
    intel_gpu = GPUInfo(vendor="intel", name="Intel UHD Graphics", vram_total_mb=1024, usable_for_inference=False)
    cfg = resolve_performance_config(_snap(gpus=[intel_gpu]), requested_profile="PERFORMANCE")
    assert cfg.execution_mode == "CPU_ONLY"
    assert cfg.effective_profile == "BALANCED"
    assert cfg.fallback_reason is not None


def test_nvidia_gpu_high_vram_enables_gpu_and_performance():
    rtx = GPUInfo(vendor="nvidia", name="RTX 4090", vram_total_mb=24576, vram_free_mb=22000, backend="cuda", usable_for_inference=True)
    cfg = resolve_performance_config(_snap(gpus=[rtx], cuda_ok=True, ollama_split="gpu_only"), requested_profile="AUTO")
    assert cfg.execution_mode == "GPU"
    assert cfg.effective_profile == "PERFORMANCE"
    assert cfg.whisper_device == "cuda"
    assert cfg.whisper_compute_type == "float16"


def test_multi_gpu_selects_best_free_vram():
    g1 = GPUInfo(vendor="nvidia", name="GTX 1650", vram_total_mb=4096, vram_free_mb=2048, backend="cuda", usable_for_inference=True)
    g2 = GPUInfo(vendor="nvidia", name="RTX 3080", vram_total_mb=10240, vram_free_mb=8192, backend="cuda", usable_for_inference=True)
    cfg = resolve_performance_config(_snap(gpus=[g1, g2], cuda_ok=True, ollama_split="unknown"), requested_profile="AUTO")
    assert cfg.execution_mode == "GPU"


def test_low_memory_selects_eco_profile():
    cfg = resolve_performance_config(_snap(total_gb=8.0, available_gb=2.5, logical=4, physical=2), requested_profile="AUTO")
    assert cfg.effective_profile == "ECO"
    assert cfg.num_ctx == 1536
    assert cfg.max_concurrent_inferences == 1


def test_remote_ollama_detection():
    assert _is_remote_url("http://127.0.0.1:11434") is False
    assert _is_remote_url("http://localhost:11434") is False
    assert _is_remote_url("http://gpu-server.internal:11434") is True
    assert _is_remote_url("http://ollama:11434") is True


def test_mlflow_hardware_experiment_registered():
    assert mlops_config.get_experiment_name("hardware_performance") == "TalentFlow-C5-Hardware-Performance"


def test_hardware_api_endpoints_work():
    fake_agent = MagicMock()
    fake_agent.config.base_url = "http://127.0.0.1:11434"
    fake_agent.config.model_name = "llama3.1:8b"
    app.dependency_overrides[get_assistant_agent] = lambda: fake_agent
    try:
        client = TestClient(app)
        r = client.get("/api/assistant/hardware")
        assert r.status_code == 200
        body = r.json()
        assert "hardware" in body and "performance" in body
        assert body["active_model"] == "llama3.1:8b"

        r_put = client.put("/api/assistant/hardware/profile", json={"profile": "ECO"})
        assert r_put.status_code == 200
        assert r_put.json()["performance"]["requested_profile"] == "ECO"

        r_bad = client.put("/api/assistant/hardware/profile", json={"profile": "TURBO"})
        assert r_bad.status_code == 422
    finally:
        app.dependency_overrides.clear()
