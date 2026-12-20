"""Model yönetimi: listeleme, indirme (devam ettirilebilir), plan gösterme.

    python -m harness.models plan                  # algılanan GPU + seçilen preset + ctx/ngl
    python -m harness.models list                  # models_dir içindeki GGUF dosyaları
    python -m harness.models download              # aktif presetin eksik modellerini indir
    python -m harness.models download --preset 12gb
    python -m harness.models download --hf unsloth/Qwen3-8B-GGUF --file Qwen3-8B-Q4_K_M.gguf
"""
from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import Callable

import httpx

from . import config as C
from . import gguf, presets


def list_local(models_dir: Path) -> list[dict]:
    out = []
    for p in sorted(models_dir.expanduser().glob("**/*.gguf")):
        if "mmproj" in p.name.lower():
            continue
        try:
            i = gguf.read(p)
            out.append({"path": str(p), "file": p.name, "name": i.name, "arch": i.arch, "size_mb": i.size_mb,
                        "layers": i.n_layer, "train_ctx": i.train_ctx, "embedding": i.is_embedding})
        except (ValueError, OSError, UnicodeDecodeError) as e:
            out.append({"path": str(p), "file": p.name, "error": str(e)})
    return out


def missing_for(cfg: C.Config, preset: str | None = None) -> list[tuple[str, str]]:
    roles = presets.PRESETS[preset]["models"] if preset else cfg.models
    need = []
    for m in roles.values():
        if m.get("hf") and not (cfg.models_dir / m["file"]).exists():
            need.append((m["hf"], m["file"]))
    return list(dict.fromkeys(need))


async def download(repo: str, file: str, dest_dir: Path,
                   progress: Callable[[int, int], None] | None = None) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / file
    part = dest.with_suffix(dest.suffix + ".part")
    url = f"https://huggingface.co/{repo}/resolve/main/{file}"
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    async with httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(60, connect=20)) as http:
        async with http.stream("GET", url, headers=headers) as r:
            if r.status_code == 416:  # zaten tamam
                part.rename(dest)
                return dest
            r.raise_for_status()
            if r.status_code == 200:
                have = 0
            total = have + int(r.headers.get("content-length", 0))
            with open(part, "ab" if have else "wb") as f:
                async for chunk in r.aiter_bytes(1 << 20):
                    f.write(chunk)
                    have += len(chunk)
                    if progress:
                        progress(have, total)
    part.rename(dest)
    gguf.read(dest)  # bozuk indirmeyi yakala
    return dest


def _bar(name: str):
    t0 = time.time()

    def cb(done: int, total: int):
        pct = 100 * done / total if total else 0
        speed = done / max(1e-3, time.time() - t0) / 2**20
        print(f"\r  {name[:44]:44} {pct:5.1f}%  {done / 2**30:5.2f}/{total / 2**30:.2f} GB  {speed:6.1f} MB/s",
              end="", flush=True)
    return cb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "list", "download", "presets"])
    ap.add_argument("--preset")
    ap.add_argument("--hf")
    ap.add_argument("--file")
    a = ap.parse_args()
    cfg = C.load()
    if a.cmd == "presets":
        for n, p in presets.PRESETS.items():
            mark = "←" if n == cfg.preset_name else " "
            print(f"{mark} {n:5} {p['label']}")
            for r, m in p["models"].items():
                print(f"        {r:8} {m['file']}  ({'GPU' if m['gpu'] else 'CPU'})")
    elif a.cmd == "plan":
        s = cfg.summary()
        g = s["gpu"]
        print(f"GPU: {g['name']} ({g['vendor']}/{g['backend']})  VRAM {g['vram_mb']} MB, boş {g['free_mb']} MB")
        print(f"preset: {s['preset']} — {s['preset_label']}")
        for r, m in s["models"].items():
            state = "✓" if m["exists"] else "✗ eksik"
            print(f"  {r:8} {Path(m['path']).name:44} ctx={m['ctx']:<6} ngl={m['ngl']:<4} "
                  f"~{m['est_vram_mb']} MB VRAM  {state}")
        print(f"CPT: {'açık' if s['train_enabled'] else 'kapalı — ' + s['train_note']}")
    elif a.cmd == "list":
        for m in list_local(cfg.models_dir):
            if "error" in m:
                print(f"  ! {m['file']}: {m['error']}")
            else:
                print(f"  {m['file']:48} {m['arch']:10} {m['size_mb']:6} MB  ctx {m['train_ctx']}"
                      f"{'  [embedding]' if m['embedding'] else ''}")
    else:
        todo = [(a.hf, a.file)] if a.hf else missing_for(cfg, a.preset)
        if not todo:
            print("eksik model yok")
        for repo, file in todo:
            print(f"indiriliyor: {repo}/{file}")
            asyncio.run(download(repo, file, cfg.models_dir, _bar(file)))
            print()


if __name__ == "__main__":
    main()
