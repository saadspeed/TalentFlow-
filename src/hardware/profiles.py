"""Adaptive performance profiles (AUTO, ECO, BALANCED, PERFORMANCE) and timeout chain."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict

from src.hardware.detector import HardwareSnapshot

PerformanceProfile = Literal["AUTO", "ECO", "BALANCED", "PERFORMANCE"]
ExecutionMode = Literal["CPU_ONLY", "HYBRID_CPU_GPU", "GPU"]


class AdaptivePerformanceConfig(BaseModel):
    """Derived runtime parameters guaranteeing strict layered timeout margins."""

    model_config = ConfigDict(extra="forbid")

    requested_profile: PerformanceProfile
    effective_profile: Literal["ECO", "BALANCED", "PERFORMANCE"]
    execution_mode: ExecutionMode
    fallback_reason: str | None = None

    # Inference settings (conservative defaults preserving reasoning & JSON quality)
    num_thread: int
    num_ctx: int
    num_predict: int
    interview_num_predict: int
    keep_alive: str
    embedding_batch_size: int
    whisper_device: Literal["cpu", "cuda"]
    whisper_compute_type: str
    whisper_cpu_threads: int
    max_concurrent_inferences: int

    # Strictly ordered timeout chain: Ollama < HTTP adapter < LangGraph agent < Proxy
    llm_timeout_seconds: float
    interview_ollama_timeout_seconds: float
    interview_http_timeout_seconds: float
    agent_default_timeout_seconds: float
    agent_interview_timeout_seconds: float
    proxy_timeout_seconds: float


def _select_execution_mode(snapshot: HardwareSnapshot) -> tuple[ExecutionMode, int]:
    """Determine real usable execution mode and max free VRAM (MB)."""
    usable_gpus = [g for g in snapshot.gpus if g.usable_for_inference]
    ollama_split = snapshot.ollama.cpu_gpu_split if snapshot.ollama else "unknown"

    if ollama_split == "gpu_only":
        max_vram = max((g.vram_free_mb or g.vram_total_mb or 0) for g in usable_gpus) if usable_gpus else 8192
        return "GPU", max_vram
    if ollama_split == "hybrid":
        max_vram = max((g.vram_free_mb or g.vram_total_mb or 0) for g in usable_gpus) if usable_gpus else 4096
        return "HYBRID_CPU_GPU", max_vram

    if not usable_gpus:
        return "CPU_ONLY", 0

    best_vram = max((g.vram_free_mb or g.vram_total_mb or 0) for g in usable_gpus)
    # llama3.1:8b Q4_K_M needs ~5.5 GB VRAM to run fully on GPU without swapping
    if best_vram >= 7500:
        return "GPU", best_vram
    if best_vram >= 4096:
        return "HYBRID_CPU_GPU", best_vram
    return "CPU_ONLY", best_vram


def _auto_profile(snapshot: HardwareSnapshot, exec_mode: ExecutionMode) -> Literal["ECO", "BALANCED", "PERFORMANCE"]:
    if exec_mode == "GPU" and snapshot.memory.total_gb >= 15.0:
        return "PERFORMANCE"
    if exec_mode == "HYBRID_CPU_GPU" and snapshot.memory.available_gb >= 6.0:
        return "BALANCED"
    if snapshot.memory.total_gb < 12.0 or snapshot.memory.available_gb < 4.0 or snapshot.cpu.logical_cores <= 4:
        return "ECO"
    if snapshot.cpu.logical_cores >= 12 and snapshot.memory.available_gb >= 10.0:
        return "BALANCED"
    return "BALANCED"


def resolve_performance_config(
    snapshot: HardwareSnapshot,
    requested_profile: PerformanceProfile | str | None = None,
) -> AdaptivePerformanceConfig:
    """Resolve an explicit or AUTO profile safely with CPU fallback if GPU is unavailable."""
    raw = (requested_profile or os.getenv("TALENTFLOW_PERFORMANCE_PROFILE", "AUTO")).strip().upper()
    if raw not in {"AUTO", "ECO", "BALANCED", "PERFORMANCE"}:
        raw = "AUTO"
    req: PerformanceProfile = raw  # type: ignore[assignment]

    exec_mode, _ = _select_execution_mode(snapshot)
    fallback_reason: str | None = None

    if req == "AUTO":
        effective = _auto_profile(snapshot, exec_mode)
    elif req == "PERFORMANCE" and exec_mode == "CPU_ONLY":
        effective = "BALANCED"
        fallback_reason = "No compatible GPU detected for llama3.1:8b; safely fell back from PERFORMANCE to BALANCED (CPU_ONLY)."
    else:
        effective = req  # type: ignore[assignment]

    logical = max(1, snapshot.cpu.logical_cores)
    physical = max(1, snapshot.cpu.physical_cores)

    if effective == "ECO":
        num_thread = max(1, min(physical, logical - 2 if logical > 2 else logical))
        num_ctx = 1536
        num_predict = 224
        interview_num_predict = 448
        keep_alive = "5m"
        batch_size = 8
        whisper_threads = max(1, min(2, physical))
        max_conc = 1
        llm_timeout = 240.0
        int_ollama_timeout = 360.0
    elif effective == "PERFORMANCE":
        num_thread = max(2, min(logical, 12))
        num_ctx = 4096
        num_predict = 384
        interview_num_predict = 768
        keep_alive = "30m"
        batch_size = 64 if exec_mode == "GPU" else 32
        whisper_threads = max(2, min(6, physical))
        max_conc = 2 if exec_mode == "GPU" else 1
        llm_timeout = 90.0 if exec_mode == "GPU" else 180.0
        int_ollama_timeout = 120.0 if exec_mode == "GPU" else 300.0
    else:  # BALANCED (default conservative profile for 16GB CPU / hybrid laptops)
        num_thread = max(2, min(6, logical - 2 if logical > 2 else logical))
        num_ctx = 2048
        num_predict = 256
        interview_num_predict = 512
        keep_alive = "15m"
        batch_size = 32 if exec_mode != "CPU_ONLY" else 16
        whisper_threads = max(2, min(4, physical))
        max_conc = 1
        llm_timeout = 180.0
        int_ollama_timeout = 300.0

    whisper_device: Literal["cpu", "cuda"] = (
        "cuda" if snapshot.torch_cuda_available and exec_mode == "GPU" else "cpu"
    )
    whisper_compute = "float16" if whisper_device == "cuda" else "int8"

    # Strict layered margins: Ollama < HTTP adapter (+20s) < LangGraph agent (+40s) < Proxy (+30s)
    int_http_timeout = int_ollama_timeout + 20.0
    agent_int_timeout = int_http_timeout + 40.0
    proxy_timeout = agent_int_timeout + 30.0

    return AdaptivePerformanceConfig(
        requested_profile=req,
        effective_profile=effective,
        execution_mode=exec_mode,
        fallback_reason=fallback_reason,
        num_thread=num_thread,
        num_ctx=num_ctx,
        num_predict=num_predict,
        interview_num_predict=interview_num_predict,
        keep_alive=keep_alive,
        embedding_batch_size=batch_size,
        whisper_device=whisper_device,
        whisper_compute_type=whisper_compute,
        whisper_cpu_threads=whisper_threads,
        max_concurrent_inferences=max_conc,
        llm_timeout_seconds=llm_timeout,
        interview_ollama_timeout_seconds=int_ollama_timeout,
        interview_http_timeout_seconds=int_http_timeout,
        agent_default_timeout_seconds=llm_timeout,
        agent_interview_timeout_seconds=agent_int_timeout,
        proxy_timeout_seconds=proxy_timeout,
    )
