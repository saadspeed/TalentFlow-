"""Hardware-aware detection and adaptive performance profiles for TalentFlow AI (C5)."""

from src.hardware.detector import (
    CPUInfo,
    GPUInfo,
    HardwareSnapshot,
    MemoryInfo,
    OllamaRuntimeInfo,
    detect_hardware,
    inspect_ollama_runtime,
)
from src.hardware.profiles import (
    AdaptivePerformanceConfig,
    ExecutionMode,
    PerformanceProfile,
    resolve_performance_config,
)
from src.hardware.runtime import (
    RuntimePerformanceManager,
    get_runtime_performance_manager,
)

__all__ = [
    "AdaptivePerformanceConfig",
    "CPUInfo",
    "ExecutionMode",
    "GPUInfo",
    "HardwareSnapshot",
    "MemoryInfo",
    "OllamaRuntimeInfo",
    "PerformanceProfile",
    "RuntimePerformanceManager",
    "detect_hardware",
    "get_runtime_performance_manager",
    "inspect_ollama_runtime",
    "resolve_performance_config",
]
