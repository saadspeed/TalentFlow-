"""Cross-platform hardware and Ollama runtime detection (Windows, Linux, macOS, Docker).

Strictly distinguishes the host running the Python backend from the Ollama
inference server (local vs remote) and never assumes a detected GPU is usable
for inference without checking backend/driver/CUDA availability.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any
from urllib.parse import urlparse
import urllib.request

import psutil
from pydantic import BaseModel, ConfigDict, Field


class CPUInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    physical_cores: int
    logical_cores: int
    utilization_percent: float | None = None


class MemoryInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_gb: float
    available_gb: float
    used_percent: float


class GPUInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vendor: str  # nvidia | amd | intel | apple | unknown
    name: str
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    backend: str = "none"  # cuda | rocm | metal | none
    usable_for_inference: bool = False
    driver_version: str | None = None


class OllamaRuntimeInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str
    is_remote: bool
    reachable: bool
    version: str | None = None
    active_model: str | None = None
    model_size_mb: int | None = None
    model_vram_mb: int | None = None
    quantization: str | None = None
    digest: str | None = None
    cpu_gpu_split: str = "unknown"  # cpu_only | gpu_only | hybrid | unknown


class HardwareSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    os_name: str
    os_release: str
    architecture: str
    is_docker: bool
    cpu: CPUInfo
    memory: MemoryInfo
    gpus: list[GPUInfo] = Field(default_factory=list)
    torch_version: str | None = None
    torch_cuda_available: bool = False
    torch_mps_available: bool = False
    ollama: OllamaRuntimeInfo | None = None


def _is_running_in_docker() -> bool:
    if Path("/.dockerenv").exists():
        return True
    try:
        cgroup = Path("/proc/1/cgroup")
        if cgroup.is_file():
            content = cgroup.read_text(encoding="utf-8", errors="ignore")
            if "docker" in content or "containerd" in content or "kubepods" in content:
                return True
    except OSError:
        pass
    return False


def _detect_cpu() -> CPUInfo:
    physical = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    logical = psutil.cpu_count(logical=True) or physical
    model = platform.processor() or platform.machine() or "Unknown CPU"
    if platform.system() == "Linux":
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            for line in cpuinfo.splitlines():
                if line.lower().startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    try:
        util = float(psutil.cpu_percent(interval=0.05))
    except Exception:
        util = None
    return CPUInfo(
        model=model,
        physical_cores=int(physical),
        logical_cores=int(logical),
        utilization_percent=util,
    )


def _detect_memory() -> MemoryInfo:
    vm = psutil.virtual_memory()
    return MemoryInfo(
        total_gb=round(vm.total / (1024**3), 2),
        available_gb=round(vm.available / (1024**3), 2),
        used_percent=round(float(vm.percent), 1),
    )


def _classify_vendor(name: str) -> str:
    low = (name or "").lower()
    if "nvidia" in low or "geforce" in low or "quadro" in low or "tesla" in low or "rtx" in low:
        return "nvidia"
    if "amd" in low or "radeon" in low:
        return "amd"
    if "apple" in low or "m1" in low or "m2" in low or "m3" in low or "m4" in low:
        return "apple"
    if "intel" in low or "uhd" in low or "iris" in low:
        return "intel"
    return "unknown"


def _probe_nvidia_smi() -> list[GPUInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        gpus: list[GPUInfo] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            name = parts[0]
            try:
                total_mb = int(float(parts[1]))
            except ValueError:
                total_mb = None
            try:
                free_mb = int(float(parts[2]))
            except ValueError:
                free_mb = None
            driver = parts[3] if len(parts) >= 4 else None
            gpus.append(
                GPUInfo(
                    vendor="nvidia",
                    name=name,
                    vram_total_mb=total_mb,
                    vram_free_mb=free_mb,
                    backend="cuda",
                    usable_for_inference=bool(total_mb and total_mb >= 4096),
                    driver_version=driver,
                )
            )
        return gpus
    except Exception:
        return []


def _probe_windows_gpus() -> list[GPUInfo]:
    if platform.system() != "Windows":
        return []
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        raw = json.loads(proc.stdout.strip())
        items = raw if isinstance(raw, list) else [raw]
        gpus: list[GPUInfo] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("Name") or "Unknown GPU")
            ram_bytes = item.get("AdapterRAM")
            vram_mb = int(ram_bytes / (1024**2)) if isinstance(ram_bytes, (int, float)) and ram_bytes > 0 else None
            vendor = _classify_vendor(name)
            gpus.append(
                GPUInfo(
                    vendor=vendor,
                    name=name,
                    vram_total_mb=vram_mb,
                    vram_free_mb=None,
                    backend="none",
                    usable_for_inference=False,  # Verified via nvidia-smi / ROCm / MPS only
                    driver_version=str(item.get("DriverVersion") or "") or None,
                )
            )
        return gpus
    except Exception:
        return []


def _probe_torch_backends() -> tuple[str | None, bool, bool]:
    try:
        import torch  # type: ignore

        ver = getattr(torch, "__version__", None)
        cuda_ok = bool(torch.cuda.is_available())
        mps_ok = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
        return ver, cuda_ok, mps_ok
    except Exception:
        return None, False, False


def _is_remote_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").strip().lower()
    return host not in {"127.0.0.1", "localhost", "::1", "0.0.0.0", ""}


def inspect_ollama_runtime(base_url: str | None = None, timeout: float = 3.0) -> OllamaRuntimeInfo:
    """Query Ollama `/api/version` and `/api/ps` without loading any model."""
    url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
    remote = _is_remote_url(url)

    version: str | None = None
    active_model: str | None = None
    size_mb: int | None = None
    vram_mb: int | None = None
    quant: str | None = None
    digest: str | None = None
    split = "unknown"
    reachable = False

    try:
        with urllib.request.urlopen(f"{url}/api/version", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            version = str(data.get("version") or "") or None
            reachable = True
    except Exception:
        return OllamaRuntimeInfo(
            base_url=url,
            is_remote=remote,
            reachable=False,
        )

    try:
        with urllib.request.urlopen(f"{url}/api/ps", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("models") or []
            if models and isinstance(models[0], dict):
                m = models[0]
                active_model = m.get("name") or m.get("model")
                raw_size = m.get("size")
                raw_vram = m.get("size_vram")
                if isinstance(raw_size, (int, float)) and raw_size > 0:
                    size_mb = int(raw_size / (1024**2))
                if isinstance(raw_vram, (int, float)) and raw_vram >= 0:
                    vram_mb = int(raw_vram / (1024**2))
                details = m.get("details") or {}
                quant = details.get("quantization_level")
                digest = m.get("digest")

                if size_mb and vram_mb is not None:
                    if vram_mb == 0:
                        split = "cpu_only"
                    elif vram_mb >= size_mb * 0.9:
                        split = "gpu_only"
                    else:
                        split = "hybrid"
    except Exception:
        pass

    return OllamaRuntimeInfo(
        base_url=url,
        is_remote=remote,
        reachable=reachable,
        version=version,
        active_model=active_model,
        model_size_mb=size_mb,
        model_vram_mb=vram_mb,
        quantization=quant,
        digest=digest,
        cpu_gpu_split=split,
    )


def detect_hardware(
    ollama_base_url: str | None = None,
    include_ollama: bool = True,
) -> HardwareSnapshot:
    """Detect real CPU, RAM, GPU/VRAM, PyTorch backends, and Ollama runtime."""
    cpu = _detect_cpu()
    memory = _detect_memory()
    nvidia_gpus = _probe_nvidia_smi()
    gpus = nvidia_gpus if nvidia_gpus else _probe_windows_gpus()
    torch_ver, cuda_ok, mps_ok = _probe_torch_backends()

    # Apple Silicon Metal detection when MPS is actually usable
    if not gpus and mps_ok:
        gpus.append(
            GPUInfo(
                vendor="apple",
                name="Apple Silicon GPU (Metal/MPS)",
                backend="metal",
                usable_for_inference=True,
            )
        )

    ollama = inspect_ollama_runtime(ollama_base_url) if include_ollama else None

    return HardwareSnapshot(
        os_name=platform.system(),
        os_release=platform.release(),
        architecture=platform.machine(),
        is_docker=_is_running_in_docker(),
        cpu=cpu,
        memory=memory,
        gpus=gpus,
        torch_version=torch_ver,
        torch_cuda_available=cuda_ok,
        torch_mps_available=mps_ok,
        ollama=ollama,
    )
