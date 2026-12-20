"""llama-server süreç yöneticisi. 8 GB VRAM'de eğitim için ana sunucuyu durdurup
sonra (yeni LoRA adaptörüyle) yeniden başlatabilmek için harness süreçleri kendisi yönetir."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import httpx

from . import hw
from .config import Config, llama_server_path, resolve


class SetupNeeded(RuntimeError):
    """llama.cpp veya modeller eksik: istemci /setup ile kurulumu başlatabilir."""


class ServerManager:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.enabled = cfg["backend"].get("manage_servers", True)
        self.procs: dict[str, subprocess.Popen] = {}
        self.log_dir = cfg.data_dir / "logs"
        self.log_dir.mkdir(exist_ok=True)
        self.lora_file = cfg.data_dir / "lora_active.json"
        self.vram: dict[str, int] = {}
        cfg.own_vram_mb = self.own_vram_mb

    def own_vram_mb(self) -> int:
        return sum(v for n, v in self.vram.items() if n in self.procs and self.procs[n].poll() is None)

    # ---------------------------------------------------------------- LoRA kaydı
    # Adaptörler ana model dosyasına göre tutulur: model değişince eski adaptör yüklenmez.
    def _lora_db(self) -> dict[str, list[str]]:
        if self.lora_file.exists():
            d = json.loads(self.lora_file.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        return {}

    def active_loras(self) -> list[str]:
        return self._lora_db().get(self.cfg.model("main")["path"], [])

    def set_active_loras(self, paths: list[str]) -> None:
        db = self._lora_db()
        db[self.cfg.model("main")["path"]] = paths
        self.lora_file.write_text(json.dumps(db, indent=1), encoding="utf-8")

    # ---------------------------------------------------------------- süreçler
    def command(self, name: str, loras: list[str] | None = None) -> list[str]:
        m = self.cfg.model(name)  # preset + kullanıcı + çalışma anı seçimleri, ctx/ngl hesaplanmış
        exe_path = llama_server_path(self.cfg.raw)
        if exe_path is None:
            raise SetupNeeded("llama-server bulunamadı (llama.cpp kurulu değil)")
        exe = str(exe_path)
        if not m.get("exists"):
            raise SetupNeeded(f"{name} modeli bulunamadı: {m['path']}  ->  "
                               f"'python -m harness.models download' ile indir")
        cmd = [exe, "-m", m["path"], "--host", "127.0.0.1", "--port", str(m["port"]),
               "-c", str(m["ctx"]), "-ngl", str(m["ngl"]), *m["flags"]]
        if name == "main":
            for lp in (loras if loras is not None else self.active_loras()):
                cmd += ["--lora", str(resolve(lp))]
        return cmd

    async def start(self, name: str, loras: list[str] | None = None, timeout: float = 300) -> None:
        if not self.enabled or self.cfg.model(name).get("url"):
            return
        await self.stop(name)
        if name == "main":
            await asyncio.sleep(0.5)
            self.cfg.gpu = hw.detect()
            self.cfg.replan()  # boş VRAM'i şimdi ölç (diğer roller başladıktan sonra)
        cmd = self.command(name, loras)
        log = open(self.log_dir / f"{name}.log", "ab")
        self.procs[name] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        self.vram[name] = int(self.cfg.model(name).get("est_vram_mb", 0))
        url = self.cfg.model_url(name)
        async with httpx.AsyncClient() as http:
            for _ in range(int(timeout * 2)):
                if self.procs[name].poll() is not None:
                    raise RuntimeError(f"{name} sunucusu kapandı, bkz. {self.log_dir / (name + '.log')}")
                try:
                    if (await http.get(f"{url}/health", timeout=2)).status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.5)
        raise RuntimeError(f"{name} sunucusu {timeout} sn içinde hazır olmadı")

    async def stop(self, name: str) -> None:
        p = self.procs.pop(name, None)
        if p and p.poll() is None:
            p.terminate()
            try:
                await asyncio.get_running_loop().run_in_executor(None, lambda: p.wait(20))
            except subprocess.TimeoutExpired:
                p.kill()

    async def start_all(self) -> None:
        for name in ("embed", "auditor", "main"):  # küçükler önce, ana model en son
            try:
                await self.start(name)
            except RuntimeError as e:
                if name == "main" or isinstance(e, SetupNeeded) and name != "embed":
                    raise
                print(f"uyarı: {e}")  # denetçi/embedding olmadan da çalışılabilir

    async def restart_all(self) -> None:
        await self.stop_all()
        await asyncio.sleep(1.5)  # VRAM'in serbest kalması için
        await self.start_all()

    def running(self) -> dict[str, bool]:
        return {n: p.poll() is None for n, p in self.procs.items()}

    async def stop_all(self) -> None:
        for name in list(self.procs):
            await self.stop(name)


def vram_free_mb() -> int | None:
    from .hw import free_vram_mb
    return free_vram_mb()
