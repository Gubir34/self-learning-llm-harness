"""Donanım presetleri ve otomatik bağlam/katman hesabı.

Bir preset, rol başına (main / auditor / embed) hangi modelin kullanılacağını ve nerede
(GPU/CPU) çalışacağını söyler. `ctx` ve `ngl` "auto" ise GGUF meta verisinden
(katman sayısı, KV head, head boyutu) ve boş VRAM'den hesaplanır:

    bütçe = boş VRAM - pay - GPU'daki diğer roller
    model sığıyorsa: ngl = hepsi, ctx = (bütçe - model - overhead) / KV_token_başı
    sığmıyorsa    : ctx = min_ctx, ngl = sığan katman oranı (kısmi offload)
"""
from __future__ import annotations

import copy
from pathlib import Path

from . import gguf
from .hw import GPUInfo

Q4B = {"file": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "hf": "unsloth/Qwen3-4B-Instruct-2507-GGUF"}
Q4B5 = {"file": "Qwen3-4B-Instruct-2507-Q5_K_M.gguf", "hf": "unsloth/Qwen3-4B-Instruct-2507-GGUF"}
Q17 = {"file": "Qwen3-1.7B-Q4_K_M.gguf", "hf": "unsloth/Qwen3-1.7B-GGUF"}
Q8B = {"file": "Qwen3-8B-Q5_K_M.gguf", "hf": "unsloth/Qwen3-8B-GGUF"}
Q14B = {"file": "Qwen3-14B-Q4_K_M.gguf", "hf": "unsloth/Qwen3-14B-GGUF"}
Q30B = {"file": "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", "hf": "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF"}
BGE = {"file": "bge-m3-Q8_0.gguf", "hf": "gpustack/bge-m3-GGUF"}


def _m(src: dict, *, gpu: bool, max_ctx: int = 32768, min_ctx: int = 4096) -> dict:
    return {**src, "gpu": gpu, "ctx": "auto", "ngl": "auto", "max_ctx": max_ctx, "min_ctx": min_ctx}


# min_vram_mb: bu preseti otomatik seçmek için gereken toplam VRAM
PRESETS: dict[str, dict] = {
    "cpu": {
        "label": "Sadece CPU (GPU yok / <4 GB)", "min_vram_mb": 0,
        "models": {"main": _m(Q4B, gpu=False, max_ctx=8192), "auditor": _m(Q17, gpu=False, max_ctx=6144),
                   "embed": _m(BGE, gpu=False, max_ctx=8192)},
        "train": {"enabled": False},
    },
    "4gb": {
        "label": "4 GB (GTX 1650, RTX 3050 4GB, RX 6500)", "min_vram_mb": 3500,
        "models": {"main": _m(Q4B, gpu=True, max_ctx=12288), "auditor": _m(Q17, gpu=False, max_ctx=6144),
                   "embed": _m(BGE, gpu=False)},
        "train": {"enabled": False},  # QLoRA 4 GB'a sığmaz
    },
    "6gb": {
        "label": "6 GB (RTX 2060, 3060 Laptop, 4050)", "min_vram_mb": 5500,
        "models": {"main": _m(Q4B, gpu=True, max_ctx=20480), "auditor": _m(Q17, gpu=False, max_ctx=6144),
                   "embed": _m(BGE, gpu=False)},
        "train": {"enabled": True, "base_hf": "unsloth/Qwen3-4B-Instruct-2507", "max_seq_len": 1024,
                  "min_vram_free_mb": 5000},
    },
    "8gb": {
        "label": "8 GB (RTX 4060, 3060 Ti, 3070, RX 7600, Arc A750)", "min_vram_mb": 7500,
        "models": {"main": _m(Q4B5, gpu=True, max_ctx=32768), "auditor": _m(Q17, gpu=False, max_ctx=8192),
                   "embed": _m(BGE, gpu=False)},
        "train": {"enabled": True, "base_hf": "unsloth/Qwen3-4B-Instruct-2507", "max_seq_len": 2048,
                  "min_vram_free_mb": 6000},
    },
    "12gb": {
        "label": "12 GB (RTX 3060 12GB, 4070, RX 6700 XT)", "min_vram_mb": 11000,
        "models": {"main": _m(Q8B, gpu=True, max_ctx=32768), "auditor": _m(Q17, gpu=True, max_ctx=8192),
                   "embed": _m(BGE, gpu=False)},
        "train": {"enabled": True, "base_hf": "unsloth/Qwen3-8B", "max_seq_len": 2048,
                  "min_vram_free_mb": 9500},
    },
    "16gb": {
        "label": "16 GB (RTX 4060 Ti 16GB, 4070 Ti S, 4080, RX 7800 XT, M-serisi 24GB)", "min_vram_mb": 15000,
        "models": {"main": _m(Q14B, gpu=True, max_ctx=32768), "auditor": _m(Q17, gpu=True, max_ctx=8192),
                   "embed": _m(BGE, gpu=True)},
        "train": {"enabled": True, "base_hf": "unsloth/Qwen3-14B", "max_seq_len": 2048,
                  "min_vram_free_mb": 13000},
    },
    "24gb": {
        "label": "24 GB+ (RTX 3090, 4090, 5090, RX 7900 XTX, M-serisi 32GB+)", "min_vram_mb": 22000,
        "models": {"main": _m(Q30B, gpu=True, max_ctx=40960), "auditor": _m(Q4B, gpu=True, max_ctx=8192),
                   "embed": _m(BGE, gpu=True)},
        # MoE modelde QLoRA + GGUF adaptör dönüşümü henüz güvenilir değil: CPT kapalı, RAG açık.
        "train": {"enabled": False},
    },
}

RESERVE_MB = 350          # sürücü/masaüstü için pay
OVERHEAD_MB = 450         # llama.cpp compute buffer (ubatch 512) + CUDA context


def pick(gpu: GPUInfo) -> str:
    if gpu.vendor == "none":
        return "cpu"
    best = "cpu"
    for name, p in PRESETS.items():
        if gpu.vram_mb >= p["min_vram_mb"] and p["min_vram_mb"] >= PRESETS[best]["min_vram_mb"]:
            best = name
    return best


def kv_types(backend: str) -> tuple[str, str, list[str]]:
    """Backend'e göre KV cache türü ve flash attention bayrağı.
    Quantize V cache flash attention ister; FA'nın her backend'de olmadığı durumda sadece K quantize."""
    if backend in ("cuda", "metal", "rocm"):
        return "q8_0", "q8_0", ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]
    if backend == "vulkan":
        return "q8_0", "f16", ["-fa", "auto", "-ctk", "q8_0"]
    return "q8_0", "q8_0", ["-fa", "auto", "-ctk", "q8_0", "-ctv", "q8_0"]  # CPU'da FA çalışır


def plan(models: dict[str, dict], gpu: GPUInfo, models_dir: Path) -> dict[str, dict]:
    """Rol başına son ayarları üret: model yolu, ctx, ngl, ek bayraklar, VRAM tahmini."""
    out = copy.deepcopy(models)
    on_gpu = gpu.vendor != "none"
    budget = (gpu.free_mb if gpu.free_mb else int(gpu.vram_mb * 0.9)) - RESERVE_MB
    ktype, vtype, kv_flags = kv_types(gpu.backend)

    # main en son: önce küçük GPU rollerini bütçeden düş
    for role in sorted(out, key=lambda r: r == "main"):
        m = out[role]
        path = Path(m["model"]) if m.get("model") else models_dir / m["file"]
        path = path.expanduser()
        m["path"] = str(path)
        m["exists"] = path.exists()
        use_gpu = on_gpu and m.get("gpu", True)
        info = gguf.read(path) if path.exists() else None
        m["info"] = None if not info else {"name": info.name, "arch": info.arch, "size_mb": info.size_mb,
                                           "layers": info.n_layer, "train_ctx": info.train_ctx}
        kv_tok = info.kv_bytes_per_token(ktype, vtype) / 2**20 if info else 0.08
        size = max(1, info.size_mb) if info else 3000
        cap = min(int(m.get("max_ctx", 32768)), info.train_ctx if info else 32768)
        min_ctx = min(int(m.get("min_ctx", 4096)), cap)

        if role == "embed":
            ctx = cap if m.get("ctx", "auto") == "auto" else int(m["ctx"])
        elif m.get("ctx", "auto") != "auto":
            ctx = int(m["ctx"])
        elif not use_gpu:
            ctx = cap
        else:
            ctx = int((budget - size - OVERHEAD_MB) / kv_tok) if kv_tok else cap
            ctx = max(min_ctx, min(cap, ctx // 1024 * 1024))

        if m.get("ngl", "auto") != "auto":
            ngl = int(m["ngl"])
        elif not use_gpu:
            ngl = 0
        else:
            need = size + ctx * kv_tok + OVERHEAD_MB
            if need <= budget:
                ngl = 999
            else:
                layers = (info.n_layer if info else 32) + 1
                frac = max(0.0, (budget - ctx * kv_tok - OVERHEAD_MB) / size)
                ngl = int(layers * frac)
        vram = 0 if ngl == 0 else int(min(1.0, ngl / ((info.n_layer if info else 32) + 1)) * size
                                      + ctx * kv_tok + OVERHEAD_MB)
        if use_gpu and ngl:
            budget -= vram
        m.update(ctx=ctx, ngl=ngl, est_vram_mb=vram)

        flags = ["--jinja", "-np", "1"]
        if role == "embed":
            flags = ["--embedding", "--pooling", "cls", "-ub", str(ctx), "-b", str(ctx)]
        else:
            flags += kv_flags + ["--reasoning-format", "deepseek"]
        if ngl == 0:
            import os
            flags += ["-t", str(max(2, (os.cpu_count() or 4) // 2))]
            if on_gpu:
                flags += ["-dev", "none"]  # CPU rolü GPU'da CUDA bağlamı/tampon açmasın
        m["flags"] = flags + list(m.get("extra", []))
    return out
