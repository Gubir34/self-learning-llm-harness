"""HTTP API. Frontend (Rust/C#/C++ fark etmez) buna bağlanır.

POST /sessions                      -> {"id"}
POST /sessions/{id}/chat {message}  -> NDJSON olay akışı (her satır bir JSON olay)
POST /sessions/{id}/confirm {id, approve}
POST /sessions/{id}/compact
GET  /jobs                          -> öğrenme işleri
POST /jobs/{id}/approve             -> CPT eğitimini başlat
POST /jobs/{id}/rollback            -> öğrenileni geri al
GET  /health
"""
from __future__ import annotations

import argparse
import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from pathlib import Path

from . import config as C
from . import gguf, hw, presets
from . import models as models_mod
from .agent import Session
from .compaction import maybe_compact
from .learning.pipeline import LearningPipeline
from .llm import LlamaClient
from .memory import Memory
from .servers import ServerManager
from .tools import ToolContext
from .web import Web


class ChatIn(BaseModel):
    message: str


class ConfirmIn(BaseModel):
    id: str
    approve: bool


class SelectModelIn(BaseModel):
    role: str
    model: str | None = None      # tam yol veya models_dir içindeki dosya adı; None = presete dön
    ctx: int | None = None
    ngl: int | None = None
    restart: bool = True


class PresetIn(BaseModel):
    name: str
    restart: bool = True


class DownloadIn(BaseModel):
    preset: str | None = None
    hf: str | None = None
    file: str | None = None


class State:
    def __init__(self, cfg: C.Config):
        self.cfg = cfg
        self.servers = ServerManager(cfg)
        self.main = LlamaClient(cfg.model_url("main"))
        self.auditor = LlamaClient(cfg.model_url("auditor"))
        self.embed = LlamaClient(cfg.model_url("embed"))
        self.memory = Memory(cfg.data_dir / "memory.db", self.embed)
        self.web = Web(cfg["web"], cfg["security"])
        self.learning = LearningPipeline(cfg, self.memory, self.web, self.main, self.auditor, self.servers)
        self.sessions: dict[str, Session] = {}
        self.downloads: dict[str, dict] = {}
        self.switch_lock = asyncio.Lock()

    def ctx_factory(self, session: Session):
        return lambda emit: ToolContext(session, self.memory, self.web, self.learning,
                                        self.cfg.workspace, emit)


def create_app(cfg: C.Config, start_servers: bool | None = None) -> FastAPI:
    st = State(cfg)

    @asynccontextmanager
    async def lifespan(app):
        if start_servers if start_servers is not None else st.servers.enabled:
            await st.servers.start_all()
        yield
        await st.servers.stop_all()
        for c in (st.main, st.auditor, st.embed):
            await c.close()
        await st.web.close()

    app = FastAPI(title="SLLH — Self-Learning LLM Harness", lifespan=lifespan)
    app.state.st = st

    def get(sid: str) -> Session:
        s = st.sessions.get(sid)
        if not s:
            raise HTTPException(404, "oturum yok")
        return s

    @app.get("/health")
    async def health():
        return {"main": await st.main.health(), "auditor": await st.auditor.health(),
                "embed": await st.embed.health()}

    @app.post("/sessions")
    async def new_session():
        s = Session(cfg, st.main)
        st.sessions[s.id] = s
        return {"id": s.id}

    @app.post("/sessions/{sid}/chat")
    async def chat(sid: str, body: ChatIn):
        s = get(sid)
        q: asyncio.Queue = asyncio.Queue()

        async def emit(ev: dict):
            await q.put(ev)

        async def runner():
            try:
                await s.run(body.message, st.ctx_factory(s), emit)
            except Exception as e:
                await q.put({"type": "error", "message": f"{type(e).__name__}: {e}"})
            finally:
                s.save(cfg.data_dir / "sessions")
                await q.put(None)

        task = asyncio.create_task(runner())

        async def stream():
            try:
                while (ev := await q.get()) is not None:
                    yield json.dumps(ev, ensure_ascii=False) + "\n"
            finally:
                if not task.done():  # istemci koptu
                    for fut in s.pending.values():
                        fut.cancel()
        return StreamingResponse(stream(), media_type="application/x-ndjson")

    @app.post("/sessions/{sid}/confirm")
    async def confirm(sid: str, body: ConfirmIn):
        return {"ok": get(sid).resolve_confirm(body.id, body.approve)}

    @app.post("/sessions/{sid}/compact")
    async def compact(sid: str):
        s = get(sid)
        async with s.lock:
            return await maybe_compact(s, force=True) or {}

    @app.get("/sessions/{sid}/status")
    async def status(sid: str):
        s = get(sid)
        used = await st.main.count_messages(s.build_messages())
        return {"tokens": used, "ctx": cfg.model("main")["ctx"], "messages": len(s.history),
                "tainted": s.taint.tainted, "suspicious": s.taint.suspicious, "has_summary": bool(s.summary)}

    # ------------------------------------------------------------ sistem / model seçimi
    @app.get("/system")
    async def system():
        s = cfg.summary()
        s["running"] = st.servers.running()
        s["presets"] = [{"name": n, "label": p["label"], "min_vram_mb": p["min_vram_mb"],
                         "models": {r: m["file"] for r, m in p["models"].items()},
                         "missing": [f for _, f in models_mod.missing_for(cfg, n)]}
                        for n, p in presets.PRESETS.items()]
        s["active_loras"] = st.servers.active_loras()
        own = {p.pid for p in st.servers.procs.values()}
        ext = [p for p in hw.gpu_processes() if p["pid"] not in own and p["mb"] >= 100]
        s["external_vram"] = ext
        m = cfg.model("main")
        max_ctx = presets.PRESETS[cfg.preset_name]["models"]["main"].get("max_ctx", 32768)
        if m.get("gpu", True) and cfg.gpu.vendor != "none" and (m["ngl"] != 999 or m["ctx"] < max_ctx // 2):
            who = ", ".join(f"{p['name']} {p['mb']} MB" for p in ext) or "başka uygulamalar"
            s["warning"] = (f"ana model kısıtlı başladı (ctx {m['ctx']}, ngl {m['ngl']}): VRAM'i {who} kullanıyor. "
                            "VRAM boşalınca sunucuları yeniden başlat.")
        return s

    @app.post("/servers/restart")
    async def restart_servers():
        """Boş VRAM'i yeniden ölç, planı yenile ve tüm llama-server'ları yeniden başlat."""
        async with st.switch_lock:
            if st.servers.enabled:
                try:
                    await st.servers.restart_all()
                except RuntimeError as e:
                    raise HTTPException(500, str(e))
            cfg.gpu = hw.detect()
            cfg.replan()
        return await system()

    @app.get("/models")
    async def models():
        return {"models_dir": str(cfg.models_dir), "local": models_mod.list_local(cfg.models_dir),
                "current": {r: m["path"] for r, m in cfg.models.items()}}

    async def _restart(roles: list[str]):
        if not st.servers.enabled:
            return
        if "main" in roles:  # VRAM'i boşalt, sonra yeniden planla
            await st.servers.stop("main")
        for r in [r for r in ("embed", "auditor", "main") if r in roles]:
            await st.servers.start(r)

    @app.post("/models/select")
    async def select_model(body: SelectModelIn):
        if body.role not in ("main", "auditor", "embed"):
            raise HTTPException(400, "rol main, auditor veya embed olmalı")
        ov = cfg.overrides()
        roles = ov.setdefault("models", {})
        if body.model is None:
            roles.pop(body.role, None)
        else:
            path = Path(body.model).expanduser()
            if not path.is_absolute():
                path = cfg.models_dir / body.model
            if not path.exists():
                raise HTTPException(404, f"model yok: {path}")
            try:
                info = gguf.read(path)
            except Exception as e:
                raise HTTPException(400, f"geçerli GGUF değil: {e}")
            if (body.role == "embed") != info.is_embedding:
                raise HTTPException(400, "embed rolü için embedding modeli, diğerleri için sohbet modeli gerekli")
            entry: dict = {"model": str(path)}
            if body.ctx:
                entry["ctx"] = body.ctx
            if body.ngl is not None:
                entry["ngl"] = body.ngl
            roles[body.role] = entry
        async with st.switch_lock:
            cfg.save_overrides(ov)
            if body.restart:
                try:
                    await _restart([body.role])
                except RuntimeError as e:
                    raise HTTPException(500, str(e))
        return cfg.summary()

    @app.post("/presets/select")
    async def select_preset(body: PresetIn):
        if body.name != "auto" and body.name not in presets.PRESETS:
            raise HTTPException(400, f"bilinmeyen preset: {body.name}")
        ov = cfg.overrides()
        ov["preset"] = None if body.name == "auto" else body.name
        ov.pop("models", None)
        async with st.switch_lock:
            cfg.save_overrides(ov)
            missing = models_mod.missing_for(cfg)
            if missing:
                return {**cfg.summary(), "warning": "eksik modeller var, önce indir: " +
                        ", ".join(f for _, f in missing)}
            if body.restart and st.servers.enabled:
                try:
                    await st.servers.restart_all()
                except RuntimeError as e:
                    raise HTTPException(500, str(e))
        return cfg.summary()

    @app.post("/models/download")
    async def start_download(body: DownloadIn):
        todo = [(body.hf, body.file)] if body.hf and body.file else models_mod.missing_for(cfg, body.preset)
        ids = []
        for repo, file in todo:
            did = file
            if st.downloads.get(did, {}).get("status") == "running":
                continue
            st.downloads[did] = {"file": file, "repo": repo, "done": 0, "total": 0, "status": "running"}

            async def run(repo=repo, file=file, did=did):
                def cb(done, total):
                    st.downloads[did].update(done=done, total=total)
                try:
                    await models_mod.download(repo, file, cfg.models_dir, cb)
                    st.downloads[did]["status"] = "done"
                    cfg.replan()
                except Exception as e:
                    st.downloads[did].update(status="error", error=str(e))
            asyncio.create_task(run())
            ids.append(did)
        return {"started": ids}

    @app.get("/downloads")
    async def downloads():
        return list(st.downloads.values())

    @app.get("/jobs")
    async def jobs():
        return [j.public() for j in sorted(st.learning.jobs.values(), key=lambda j: -j.created)]

    @app.post("/jobs/{jid}/approve")
    async def approve(jid: str):
        try:
            return (await st.learning.approve(jid)).public()
        except KeyError:
            raise HTTPException(404, "iş yok")
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.post("/jobs/{jid}/rollback")
    async def rollback(jid: str):
        if jid not in st.learning.jobs:
            raise HTTPException(404, "iş yok")
        return {"message": st.learning.rollback(jid)}

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--no-servers", action="store_true", help="llama-server'ları başlatma (zaten çalışıyor)")
    a = ap.parse_args()
    cfg = C.load(a.config)
    import uvicorn
    app = create_app(cfg, start_servers=False if a.no_servers else None)
    uvicorn.run(app, host=cfg["backend"]["host"], port=cfg["backend"]["port"], log_level="warning")


if __name__ == "__main__":
    main()
