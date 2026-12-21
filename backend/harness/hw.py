"""GPU / bellek algılama: NVIDIA (nvidia-smi), AMD (amdgpu sysfs), Intel/diğer (Vulkan),
Apple Silicon (birleşik bellek), yoksa CPU. `HARNESS_VRAM_MB` ile elle geçersiz kılınabilir."""
from __future__ import annotations

import glob
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass


@dataclass
class GPUInfo:
    vendor: str        # nvidia | amd | intel | apple | none
    name: str
    vram_mb: int       # toplam
    free_mb: int       # şu an boş (bilinmiyorsa toplamın %90'ı)
    backend: str       # cuda | rocm | vulkan | metal | cpu
    ram_mb: int

    def dict(self) -> dict:
        return asdict(self)


def _ram_mb() -> int:
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    if platform.system() == "Darwin":
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
        return int(out.strip() or 0) // 2**20
    return 0


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _nvidia() -> GPUInfo | None:
    if not shutil.which("nvidia-smi"):
        return None
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[1].isdigit():
            gpus.append((parts[0], int(parts[1]), int(parts[2])))
    if not gpus:
        return None
    name, total, free = max(gpus, key=lambda g: g[1])  # en büyük kart
    return GPUInfo("nvidia", name, total, free, "cuda", _ram_mb())


def _amd() -> GPUInfo | None:
    best = None
    for dev in glob.glob("/sys/class/drm/card*/device"):
        try:
            if open(f"{dev}/vendor").read().strip() != "0x1002":
                continue
            total = int(open(f"{dev}/mem_info_vram_total").read()) // 2**20
            used = int(open(f"{dev}/mem_info_vram_used").read()) // 2**20
        except (OSError, ValueError):
            continue
        if total < 1024:  # APU'nun küçük ayrılmış belleği
            continue
        if not best or total > best[0]:
            best = (total, total - used)
    if not best:
        return None
    backend = "rocm" if (os.path.isdir("/opt/rocm") or shutil.which("hipcc")) else "vulkan"
    return GPUInfo("amd", "AMD GPU", best[0], best[1], backend, _ram_mb())


def _apple() -> GPUInfo | None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    ram = _ram_mb()
    # macOS varsayılan olarak birleşik belleğin ~%65-75'ini GPU'ya ayırır
    return GPUInfo("apple", "Apple Silicon", int(ram * 0.70), int(ram * 0.60), "metal", ram)


def _intel_or_vulkan() -> GPUInfo | None:
    if not shutil.which("vulkaninfo"):
        return None
    out = _run(["vulkaninfo", "--summary"])
    name = ""
    for line in out.splitlines():
        if "deviceName" in line and "llvmpipe" not in line:
            name = line.split("=", 1)[-1].strip()
            break
    if not name:
        return None
    vendor = "intel" if "Intel" in name else "other"
    # Vulkan özetinde güvenilir VRAM yok; Intel Arc için 8 GB varsay, HARNESS_VRAM_MB ile düzelt.
    vram = 8192 if "Arc" in name else 2048
    return GPUInfo(vendor, name, vram, int(vram * 0.9), "vulkan", _ram_mb())


def detect() -> GPUInfo:
    info = _nvidia() or _amd() or _apple() or _intel_or_vulkan() or \
        GPUInfo("none", "CPU", 0, 0, "cpu", _ram_mb())
    if os.environ.get("HARNESS_VRAM_MB"):
        v = int(os.environ["HARNESS_VRAM_MB"])
        info.vram_mb, info.free_mb = v, int(v * 0.95)
    if os.environ.get("HARNESS_BACKEND"):
        info.backend = os.environ["HARNESS_BACKEND"]
    return info


def free_vram_mb() -> int | None:
    g = detect()
    return g.free_mb if g.vendor != "none" else None


def gpu_processes() -> list[dict]:
    """GPU belleği kullanan süreçler (şimdilik yalnızca NVIDIA)."""
    if not shutil.which("nvidia-smi"):
        return []
    out = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits"])
    procs = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit() and parts[2].isdigit():
            parent, base = os.path.basename(os.path.dirname(parts[1])), os.path.basename(parts[1])
            name = base if parent in ("bin", "sbin", "") else f"{parent}/{base}"  # ör. ollama/llama-server
            procs.append({"pid": int(parts[0]), "name": name, "path": parts[1],
                          "mb": int(parts[2])})
    return procs


def pid_alive(pid: int) -> bool:
    """Süreç hâlâ çalışıyor mu (Windows'ta ctypes, diğerlerinde sinyal 0)."""
    if pid <= 0:
        return False
    if platform.system() == "Windows":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
