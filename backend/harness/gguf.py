"""Bağımlılıksız, minimal GGUF meta veri okuyucu.

Sadece VRAM hesabı için gereken alanları okur (katman sayısı, KV head sayısı, head boyutu,
eğitim bağlam uzunluğu). Tensörleri yüklemez; büyük dosyalarda bile milisaniyeler sürer.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}


@dataclass
class ModelInfo:
    path: str
    size_mb: int
    arch: str
    name: str
    n_layer: int
    n_kv_head: int
    k_len: int
    v_len: int
    train_ctx: int
    is_embedding: bool

    def kv_bytes_per_token(self, k_type: str = "q8_0", v_type: str = "q8_0") -> float:
        bpe = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32, "f32": 4.0}
        return self.n_layer * self.n_kv_head * (self.k_len * bpe.get(k_type, 2.0) +
                                                self.v_len * bpe.get(v_type, 2.0))


def _read_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _read_val(f, t: int, keep: bool):
    if t in _SCALAR:
        fmt = _SCALAR[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if t == 8:
        return _read_str(f)
    if t == 9:
        (it,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        if it in _SCALAR and not keep:
            f.seek(n * struct.calcsize(_SCALAR[it]), 1)
            return None
        if it == 8 and not keep:
            for _ in range(n):
                (ln,) = struct.unpack("<Q", f.read(8))
                f.seek(ln, 1)
            return None
        return [_read_val(f, it, True) for _ in range(n)]
    raise ValueError(f"bilinmeyen GGUF tipi {t}")


@lru_cache(maxsize=64)
def _read(path: str, mtime: float) -> ModelInfo:
    meta: dict = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"GGUF dosyası değil: {path}")
        (version,) = struct.unpack("<I", f.read(4))
        if version < 2:
            raise ValueError("çok eski GGUF sürümü")
        _, n_kv = struct.unpack("<QQ", f.read(16))
        for _ in range(n_kv):
            key = _read_str(f)
            (t,) = struct.unpack("<I", f.read(4))
            keep = not key.startswith("tokenizer.")
            val = _read_val(f, t, keep)
            if keep:
                meta[key] = val
    arch = meta.get("general.architecture", "")
    g = lambda k, d=0: meta.get(f"{arch}.{k}", d)  # noqa: E731
    n_head = g("attention.head_count", 1)
    n_head = max(n_head) if isinstance(n_head, list) else n_head
    n_kv = g("attention.head_count_kv", n_head)
    n_kv = max(n_kv) if isinstance(n_kv, list) else n_kv
    head_dim = g("embedding_length", 0) // max(1, n_head)
    return ModelInfo(
        path=path, size_mb=Path(path).stat().st_size // 2**20, arch=arch,
        name=meta.get("general.name", Path(path).stem),
        n_layer=int(g("block_count", 0)), n_kv_head=int(n_kv),
        k_len=int(g("attention.key_length", head_dim)), v_len=int(g("attention.value_length", head_dim)),
        train_ctx=int(g("context_length", 4096)),
        is_embedding=arch in ("bert", "nomic-bert", "jina-bert-v2", "xlm-roberta") or "pooling_type" in str(meta.keys()),
    )


def read(path: str | Path) -> ModelInfo:
    p = str(Path(path).resolve())
    return _read(p, Path(p).stat().st_mtime)
