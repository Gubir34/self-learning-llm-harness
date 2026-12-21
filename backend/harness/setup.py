"""İlk açılış kurulumu: llama.cpp'nin hazır derlenmiş sürümünü ve presetin modellerini indirir.

llama.cpp her derlemede (b13551 gibi) hazır paketler yayınlar. Platforma ve GPU'ya göre seçim:
  Windows x64   NVIDIA -> CUDA (+ cudart), AMD/Intel -> Vulkan, GPU yok -> CPU
  Windows arm64 GPU -> Vulkan, yoksa CPU
  Linux         GPU -> Vulkan (NVIDIA/AMD/Intel hepsinde çalışır), yoksa CPU
                (CUDA isteyen: scripts/build_llama.sh ile kaynaktan derler)
  macOS arm64   Metal
  macOS Intel   hazır sürüm yok -> kaynaktan derleme gerekir
İndirilen dosyalar ROOT/llama.cpp/bin altına konur; config.llama_server_path() orayı bulur.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Callable

import httpx

from . import config as C
from . import hw
from . import models as models_mod

RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"
Progress = Callable[[dict], None]


class SetupError(RuntimeError):
    pass


def _arch() -> str:
    m = platform.machine().lower()
    return "arm64" if m in ("arm64", "aarch64") else "x64"


def _cuda_driver_version() -> float:
    out = ""
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        pass
    m = re.search(r"CUDA Version:\s*([\d.]+)", out)
    return float(m.group(1)) if m else 0.0


def choose(gpu: hw.GPUInfo, system: str | None = None, arch: str | None = None,
           cuda: float | None = None) -> tuple[list[str], str]:
    """(asset adı sonekleri, backend). İlk sonek ana paket, varsa ikincisi cudart."""
    system = system or platform.system()
    arch = arch or _arch()
    has_gpu = gpu.vendor != "none"
    if system == "Windows":
        if gpu.vendor == "nvidia" and arch == "x64":
            v = "13.5" if (cuda if cuda is not None else _cuda_driver_version()) >= 13.0 else "12.4"
            return [f"bin-win-cuda-{v}-x64.zip", f"cudart-llama-bin-win-cuda-{v}-x64.zip"], "cuda"
        if has_gpu:
            return [f"bin-win-vulkan-{arch}.zip"], "vulkan"
        return [f"bin-win-cpu-{arch}.zip"], "cpu"
    if system == "Darwin":
        if arch != "arm64":
            raise SetupError("Intel Mac için llama.cpp hazır sürümü yok: `brew install llama.cpp` ile kur, "
                             "config.toml [paths].llama_server = \"llama-server\" yap")
        return ["bin-macos-arm64.tar.gz"], "metal"
    if system == "Linux":
        if has_gpu:
            return [f"bin-ubuntu-vulkan-{arch}.tar.gz"], "vulkan"
        return [f"bin-ubuntu-{arch}.tar.gz"], "cpu"
    raise SetupError(f"{system} için hazır llama.cpp yok; kaynaktan derle (scripts/build_llama.sh)")


def _match(assets: list[dict], suffix: str) -> dict | None:
    for a in assets:
        n = a["name"]
        if n == suffix or (n.startswith("llama-") and n.endswith("-" + suffix)):
            return a
    return None


async def _download(http: httpx.AsyncClient, url: str, dest: Path, progress: Progress, label: str) -> None:
    async with http.stream("GET", url) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(dest, "wb") as f:
            async for chunk in r.aiter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                progress({"stage": "llama.cpp", "file": label, "done": done, "total": total})


def _extract(archive: Path, into: Path) -> None:
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)
    else:
        with tarfile.open(archive) as t:
            t.extractall(into, filter="data")


async def install_llama(gpu: hw.GPUInfo, progress: Progress, dest: Path | None = None) -> Path:
    dest = dest or (C.ROOT / "llama.cpp")
    suffixes, backend = choose(gpu)
    async with httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(60, connect=20),
                                 headers={"Accept": "application/vnd.github+json"}) as http:
        r = await http.get(RELEASES)
        r.raise_for_status()
        rel = next((x for x in r.json() if _match(x.get("assets", []), suffixes[0])), None)
        if not rel:
            raise SetupError(f"llama.cpp sürümlerinde '{suffixes[0]}' bulunamadı")
        assets = [_match(rel["assets"], s) for s in suffixes]
        with tempfile.TemporaryDirectory(prefix="sllh-llama-") as tmp:
            tmp = Path(tmp)
            ex = tmp / "x"
            for a in assets:
                if a is None:
                    continue
                arc = tmp / a["name"]
                await _download(http, a["browser_download_url"], arc, progress, a["name"])
                progress({"stage": "llama.cpp", "file": a["name"], "msg": "açılıyor"})
                _extract(arc, ex)
            exe = f"llama-server{C.EXE}"
            found = next((p for p in ex.rglob(exe) if p.is_file()), None)
            if not found:
                raise SetupError(f"arşivde {exe} yok")
            bindir = found.parent
            # cudart arşivi düz DLL'ler içerir; ayrı klasöre açıldıysa bin'e taşı
            for p in ex.rglob("*.dll"):
                if p.parent != bindir and not (bindir / p.name).exists():
                    shutil.move(str(p), bindir / p.name)
            if (dest / "bin").exists():
                shutil.rmtree(dest / "bin")
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(bindir), dest / "bin")
    if os.name != "nt":
        for p in (dest / "bin").iterdir():
            if p.is_file() and not p.suffix:
                p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    (dest / "HARNESS_BACKEND").write_text(backend, encoding="utf-8")
    (dest / "VERSION").write_text(rel["tag_name"], encoding="utf-8")
    progress({"stage": "llama.cpp", "msg": f"kuruldu: {rel['tag_name']} ({backend})"})
    return dest / "bin" / f"llama-server{C.EXE}"


def status(cfg: C.Config) -> dict:
    llama = C.llama_server_path(cfg.raw)
    missing = [f for _, f in models_mod.missing_for(cfg)]
    custom_missing = [r for r, m in cfg.models.items() if not m.get("exists") and not m.get("hf")]
    return {"llama_server": str(llama) if llama else None, "missing_models": missing,
            "custom_missing": custom_missing,
            "ok": bool(llama) and not missing and not custom_missing}


async def run(cfg: C.Config, progress: Progress) -> None:
    """Eksik olanları kur: önce llama.cpp, sonra presetin modelleri."""
    if not C.llama_server_path(cfg.raw):
        await install_llama(cfg.gpu, progress)
        cfg.gpu = hw.detect()
        marker = C.ROOT / "llama.cpp" / "HARNESS_BACKEND"
        if marker.exists():
            cfg.gpu.backend = marker.read_text(encoding="utf-8").strip()
        cfg.replan()
    for repo, file in models_mod.missing_for(cfg):
        def cb(done, total, file=file):
            progress({"stage": "model", "file": file, "done": done, "total": total})
        progress({"stage": "model", "file": file, "msg": "indiriliyor"})
        await models_mod.download(repo, file, cfg.models_dir, cb)
    cfg.replan()
    st = status(cfg)
    if st["custom_missing"]:
        raise SetupError("özel seçilen model dosyası bulunamadı: " + ", ".join(st["custom_missing"]))
    progress({"stage": "done", "msg": "kurulum tamam"})
