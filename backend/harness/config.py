"""config.toml yükleyici + preset/model çözümü.

Öncelik (sonraki öncekini ezer):
  preset (donanıma göre otomatik veya [profile].preset)
  -> config.toml [models.*] / [train]
  -> data/model_overrides.json (istemciden çalışma anında seçilen model/preset)
"""
from __future__ import annotations

import copy
import json
import os
import platform
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

from . import hw, presets

# BUNDLE: salt okunur kaynaklar (varsayılan config.toml, değerlendirme seti).
# ROOT  : yazılabilir kök (data/, workspace/, indirilen llama.cpp). Geliştirmede ikisi de depo kökü;
#         paketlenmiş (PyInstaller) sürümde ROOT kullanıcı veri klasörüdür.
FROZEN = getattr(sys, "frozen", False)
BUNDLE = Path(getattr(sys, "_MEIPASS", "")) if FROZEN else Path(__file__).resolve().parents[2]
# Paketin kök klasörü (SLLH/): sllh-server/sllh-server'ın iki üstü. Intel Mac paketinde
# hazır llama.cpp olmadığı için CI'da derlenen llama-server buraya (SLLH/llama.cpp/bin) konur.
APP_DIR = Path(sys.executable).resolve().parent.parent if FROZEN else None


def user_data_dir() -> Path:
    if platform.system() == "Windows":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "SLLH"
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Application Support" / "SLLH"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "sllh"


ROOT = Path(os.environ["SLLH_HOME"]).expanduser() if os.environ.get("SLLH_HOME") else (
    user_data_dir() if FROZEN else BUNDLE)
EXE = ".exe" if platform.system() == "Windows" else ""


def _first_run() -> None:
    """Paketlenmiş sürümde varsayılan dosyaları kullanıcı klasörüne kopyala (varsa dokunma)."""
    if ROOT == BUNDLE:
        return
    for rel in ("config.toml", "data/eval_retention.jsonl"):
        src, dst = BUNDLE / rel, ROOT / rel
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def llama_server_path(raw: dict) -> Path | None:
    """[paths].llama_server = "auto" ise sırayla: kurulumun indirdiği, ~/llama.cpp derlemesi, PATH."""
    conf = raw.get("paths", {}).get("llama_server", "auto")
    cands = []
    if conf and conf != "auto":
        cands.append(_expand(conf) if ("/" in conf or "\\" in conf) else Path(shutil.which(conf) or conf))
    cands.append(ROOT / "llama.cpp" / "bin" / f"llama-server{EXE}")
    if APP_DIR:
        cands.append(APP_DIR / "llama.cpp" / "bin" / f"llama-server{EXE}")
    cands.append(Path.home() / "llama.cpp" / "build" / "bin" / f"llama-server{EXE}")
    which = shutil.which("llama-server")
    if which:
        cands.append(Path(which))
    if platform.system() == "Darwin":
        # Finder'dan açılan uygulamaların PATH'inde Homebrew yoktur
        cands += [Path("/opt/homebrew/bin/llama-server"), Path("/usr/local/bin/llama-server")]
    for c in cands:
        if c.is_file():
            return c
    return None


DEFAULT_PORTS = {"main": 8080, "auditor": 8081, "embed": 8082}


def _expand(p: str) -> Path:
    path = Path(os.path.expanduser(p))
    return path if path.is_absolute() else ROOT / path


def resolve(p: str) -> Path:
    return _expand(p)


class Config:
    def __init__(self, raw: dict[str, Any], gpu: hw.GPUInfo | None = None):
        self.raw = raw
        # ServerManager bunu bağlar: harness'ın kendi çalışan sunucularının VRAM'i (MB).
        # Plan yapılırken bu bellek "boş" sayılır, yoksa çalışan ana model kendine yer bulamaz.
        self.own_vram_mb = lambda: 0
        self.gpu = gpu or hw.detect()
        if gpu is None and not os.environ.get("HARNESS_BACKEND"):
            # build_llama.sh derlenen backend'i yazar (ör. NVIDIA kartta Vulkan derlemesi)
            exe = llama_server_path(raw)
            marker = exe.parent.parent / "HARNESS_BACKEND" if exe else None
            if marker and marker.exists():
                self.gpu.backend = marker.read_text(encoding="utf-8").strip() or self.gpu.backend
        self.replan()

    # ---------------------------------------------------------------- erişim
    def __getitem__(self, key: str) -> Any:
        if key == "train":
            return self.train
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def path(self, key: str) -> Path:
        return _expand(self.raw["paths"][key])

    @property
    def data_dir(self) -> Path:
        d = self.path("data_dir")
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def workspace(self) -> Path:
        d = self.path("workspace")
        d.mkdir(parents=True, exist_ok=True)
        return d.resolve()

    @property
    def models_dir(self) -> Path:
        return _expand(self.raw.get("profile", {}).get("models_dir", "models"))

    def model(self, name: str) -> dict[str, Any]:
        return self.models[name]

    def model_url(self, name: str) -> str:
        m = self.models[name]
        return m.get("url") or f"http://127.0.0.1:{m['port']}"

    # ---------------------------------------------------------------- çalışma anı seçimleri
    @property
    def overrides_file(self) -> Path:
        return self.data_dir / "model_overrides.json"

    def overrides(self) -> dict:
        f = self.overrides_file
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def save_overrides(self, ov: dict) -> None:
        self.overrides_file.write_text(json.dumps(ov, indent=1, ensure_ascii=False), encoding="utf-8")
        self.replan()

    def replan(self) -> None:
        ov = self.overrides()
        prof = self.raw.get("profile", {})
        name = ov.get("preset") or prof.get("preset", "auto")
        if name == "auto":
            name = presets.pick(self.gpu)
        if name not in presets.PRESETS:
            raise ValueError(f"bilinmeyen preset: {name}. Seçenekler: {', '.join(presets.PRESETS)}")
        self.preset_name = name
        p = presets.PRESETS[name]
        user_models = self.raw.get("models", {})
        merged: dict[str, dict] = {}
        custom_main = False
        for role in ("main", "auditor", "embed"):
            m = copy.deepcopy(p["models"][role])
            for src in (user_models.get(role, {}), ov.get("models", {}).get(role, {})):
                if src.get("model") or src.get("file"):
                    m.pop("hf", None)
                    m.pop("model", None)
                    m.pop("file", None)
                    if role == "main":
                        custom_main = True
                m.update(src)
            m.setdefault("port", DEFAULT_PORTS[role])
            merged[role] = m
        gpu = copy.copy(self.gpu)
        if gpu.vendor != "none":
            gpu.free_mb = min(gpu.vram_mb, gpu.free_mb + self.own_vram_mb())
        self.models = presets.plan(merged, gpu, self.models_dir)

        t = {**self.raw.get("train", {}), **p["train"]}
        user_t = self.raw.get("train", {})
        for k in ("base_hf", "max_seq_len", "min_vram_free_mb", "enabled"):
            if k in user_t:
                t[k] = user_t[k]
        if custom_main and "base_hf" not in user_t and "base_hf" not in ov.get("train", {}):
            t["enabled"] = False
            t["disabled_reason"] = ("özel ana model seçildi ama eğitim tabanı ([train].base_hf) tanımlı değil; "
                                    "LoRA adaptörü modele uymaz")
        elif not t.get("enabled", True):
            t["disabled_reason"] = f"'{name}' presetinde CPT kapalı (VRAM yetersiz veya desteklenmiyor)"
        elif not (t.get("python") and _expand(t["python"]).exists()):
            t["enabled"] = False
            t["disabled_reason"] = ("eğitim ortamı kurulu değil (scripts/setup_train_env.sh); "
                                    "öğrenme isteklerinde RAG kullanılır")
        t.update(ov.get("train", {}))
        self.train = t

    def summary(self) -> dict:
        return {
            "preset": self.preset_name, "preset_label": presets.PRESETS[self.preset_name]["label"],
            "gpu": self.gpu.dict(),
            "models": {r: {k: m.get(k) for k in ("path", "exists", "ctx", "ngl", "est_vram_mb", "info", "gpu", "hf", "file")}
                       for r, m in self.models.items()},
            "train_enabled": self.train.get("enabled", True),
            "train_note": self.train.get("disabled_reason", ""),
        }


def load(path: str | os.PathLike | None = None, gpu: hw.GPUInfo | None = None) -> Config:
    _first_run()
    p = Path(path or os.environ.get("HARNESS_CONFIG") or
             (ROOT / "config.toml" if (ROOT / "config.toml").exists() else BUNDLE / "config.toml"))
    with open(p, "rb") as f:
        return Config(tomllib.load(f), gpu)
