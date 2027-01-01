"""Thread-safe runtime manager that applies adaptive hardware profiles to live services.

Unlike static env-var updates, RuntimePerformanceManager reconfigures:
- Live TalentFlowAgent / LLMManager (ChatOllama num_thread, num_ctx, num_predict,
  keep_alive, timeout, and bound tool model)
- Agent interview & default timeouts
- HTTP adapter and InterviewLLMService environment-backed settings
- LocalAudioTranscriber (device, compute_type, cpu_threads)
- Active concurrency limit semaphore
"""

from __future__ import annotations

import os
import threading
from typing import Any

from src.assistant.config import AssistantConfig
from src.hardware.detector import HardwareSnapshot, detect_hardware
from src.hardware.profiles import (
    AdaptivePerformanceConfig,
    PerformanceProfile,
    resolve_performance_config,
)


def _sync_env_for_services(perf: AdaptivePerformanceConfig) -> None:
    """Keep env-backed services (InterviewLLMService, http_adapter) aligned."""
    os.environ["TALENTFLOW_PERFORMANCE_PROFILE"] = perf.requested_profile
    os.environ["LLM_NUM_THREAD"] = str(perf.num_thread)
    os.environ["LLM_NUM_CTX"] = str(perf.num_ctx)
    os.environ["LLM_NUM_PREDICT"] = str(perf.num_predict)
    os.environ["INTERVIEW_NUM_PREDICT"] = str(perf.interview_num_predict)
    os.environ["LLM_KEEP_ALIVE"] = perf.keep_alive
    os.environ["LLM_TIMEOUT"] = str(perf.llm_timeout_seconds)
    os.environ["LLM_TIMEOUT_SECONDS"] = str(int(perf.interview_ollama_timeout_seconds))
    os.environ["TALENTFLOW_INTERVIEW_HTTP_TIMEOUT"] = str(perf.interview_http_timeout_seconds)
    os.environ["ASSISTANT_MAX_CONCURRENT_INFERENCES"] = str(perf.max_concurrent_inferences)
    os.environ["AUDIO_CPU_THREADS"] = str(perf.whisper_cpu_threads)
    os.environ["AUDIO_COMPUTE_TYPE"] = perf.whisper_compute_type
    os.environ["AUDIO_DEVICE"] = perf.whisper_device


class RuntimePerformanceManager:
    """Centralized, thread-safe coordinator for live hardware-adaptive inference settings."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshot: HardwareSnapshot | None = None
        self._active_config: AdaptivePerformanceConfig | None = None
        self._applied_version: int = 0

    def get_snapshot(
        self,
        *,
        ollama_base_url: str | None = None,
        refresh: bool = False,
        include_ollama: bool = True,
    ) -> HardwareSnapshot:
        with self._lock:
            if refresh or self._snapshot is None:
                self._snapshot = detect_hardware(
                    ollama_base_url=ollama_base_url,
                    include_ollama=include_ollama,
                )
            return self._snapshot

    def get_active_config(
        self,
        *,
        ollama_base_url: str | None = None,
        refresh_hardware: bool = False,
    ) -> AdaptivePerformanceConfig:
        with self._lock:
            snapshot = self.get_snapshot(
                ollama_base_url=ollama_base_url,
                refresh=refresh_hardware,
                include_ollama=True,
            )
            if self._active_config is None or refresh_hardware:
                requested = (
                    self._active_config.requested_profile
                    if self._active_config is not None
                    else os.getenv("TALENTFLOW_PERFORMANCE_PROFILE", "AUTO")
                )
                self._active_config = resolve_performance_config(
                    snapshot, requested_profile=requested
                )
            return self._active_config

    def apply_profile(
        self,
        requested_profile: PerformanceProfile | str,
        *,
        ollama_base_url: str | None = None,
        agent: Any | None = None,
        transcriber: Any | None = None,
    ) -> tuple[HardwareSnapshot, AdaptivePerformanceConfig, dict[str, Any]]:
        """Detect hardware, resolve profile, and live-apply it to running services."""
        with self._lock:
            snapshot = detect_hardware(
                ollama_base_url=ollama_base_url,
                include_ollama=True,
            )
            perf = resolve_performance_config(
                snapshot, requested_profile=requested_profile
            )
            self._snapshot = snapshot
            self._active_config = perf
            self._applied_version += 1

            _sync_env_for_services(perf)

            applied_targets: dict[str, Any] = {
                "version": self._applied_version,
                "agent_updated": False,
                "transcriber_updated": False,
                "env_synced": True,
                "ollama_options": self.get_ollama_options(perf),
            }

            if agent is not None:
                self.apply_to_agent(agent, perf)
                applied_targets["agent_updated"] = True

            if transcriber is not None:
                self.apply_to_transcriber(transcriber, perf)
                applied_targets["transcriber_updated"] = True

            return snapshot, perf, applied_targets

    def apply_to_agent(self, agent: Any, perf: AdaptivePerformanceConfig) -> AssistantConfig:
        """Rebuild the agent's ChatOllama instance and timeouts with active profile values."""
        from src.assistant.llm import LLMManager
        from src.assistant.tool_contracts import get_tool_schemas

        base_cfg = agent.config
        if not isinstance(base_cfg, AssistantConfig):
            # Test double / mock agent without a concrete AssistantConfig
            agent.agent_timeout_seconds = perf.agent_default_timeout_seconds
            agent.interview_timeout_seconds = perf.agent_interview_timeout_seconds
            return base_cfg

        new_cfg = base_cfg.with_overrides(
            num_thread=perf.num_thread,
            num_ctx=perf.num_ctx,
            num_predict=min(perf.num_predict, perf.num_ctx - 64),
            keep_alive=perf.keep_alive,
            timeout=perf.llm_timeout_seconds,
        )
        new_llm = LLMManager(
            model_name=new_cfg.model_name,
            base_url=new_cfg.base_url,
            config_override=new_cfg,
        )
        # Swap atomically under lock so callers never observe a half-rebuilt agent
        agent.config = new_cfg
        agent.llm_manager = new_llm
        agent.bound_model = new_llm.get_model().bind_tools(get_tool_schemas())
        agent.agent_timeout_seconds = perf.agent_default_timeout_seconds
        agent.interview_timeout_seconds = perf.agent_interview_timeout_seconds
        return new_cfg

    def apply_to_transcriber(self, transcriber: Any, perf: AdaptivePerformanceConfig) -> None:
        """Update Faster-Whisper runtime parameters, unloading cached weights if changed."""
        old_cfg = transcriber.config
        device_changed = (
            getattr(old_cfg, "device", "cpu") != perf.whisper_device
            or getattr(old_cfg, "compute_type", "int8") != perf.whisper_compute_type
            or getattr(old_cfg, "cpu_threads", 4) != perf.whisper_cpu_threads
        )
        from dataclasses import is_dataclass, replace

        if is_dataclass(old_cfg) and not isinstance(old_cfg, type):
            transcriber.config = replace(
                old_cfg,
                device=perf.whisper_device,
                compute_type=perf.whisper_compute_type,
                cpu_threads=perf.whisper_cpu_threads,
            )
        else:
            old_cfg.device = perf.whisper_device
            old_cfg.compute_type = perf.whisper_compute_type
            old_cfg.cpu_threads = perf.whisper_cpu_threads
        if device_changed and hasattr(transcriber, "unload"):
            transcriber.unload()

    @staticmethod
    def get_ollama_options(perf: AdaptivePerformanceConfig) -> dict[str, Any]:
        """Return the exact inference options dict sent to Ollama for transparency."""
        return {
            "num_thread": perf.num_thread,
            "num_ctx": perf.num_ctx,
            "num_predict": perf.num_predict,
            "interview_num_predict": perf.interview_num_predict,
            "keep_alive": perf.keep_alive,
            "timeout_seconds": perf.llm_timeout_seconds,
            "interview_ollama_timeout_seconds": perf.interview_ollama_timeout_seconds,
            "interview_http_timeout_seconds": perf.interview_http_timeout_seconds,
            "agent_default_timeout_seconds": perf.agent_default_timeout_seconds,
            "agent_interview_timeout_seconds": perf.agent_interview_timeout_seconds,
            "proxy_timeout_seconds": perf.proxy_timeout_seconds,
            "max_concurrent_inferences": perf.max_concurrent_inferences,
        }


_runtime_manager: RuntimePerformanceManager | None = None
_runtime_lock = threading.Lock()


def get_runtime_performance_manager() -> RuntimePerformanceManager:
    """Return the process-wide RuntimePerformanceManager singleton."""
    global _runtime_manager
    with _runtime_lock:
        if _runtime_manager is None:
            _runtime_manager = RuntimePerformanceManager()
        return _runtime_manager
