"""Ajan döngüsü: model -> araç çağrısı -> güvenlik kontrolü -> çalıştır -> sonuç -> model."""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import secrets
from pathlib import Path
from typing import Awaitable, Callable

from . import tools as T
from .compaction import maybe_compact
from .config import Config
from .llm import LlamaClient, LLMError
from .security import SYSTEM_SECURITY_RULES, Taint, scan, spotlight

Emit = Callable[[dict], Awaitable[None]]

SYSTEM_PROMPT = """\
Sen yerel çalışan, araç kullanabilen bir yardımcı ajansın. Bugün: {today}.
Bilgin eğitim tarihinde donmuş durumda; güncel veya emin olmadığın konularda önce `recall`
ile belleğe bak, yoksa `web_search` ve `fetch_url` ile araştır. Kaynak göstererek cevap ver.

Kendini geliştirme: Bir konuda tekrar tekrar eksik kaldığını fark edersen veya kullanıcı isterse
`request_learning` ile kalıcı öğrenme iste. Kısa notlar için `remember` yeterli.
Bu istekleri ayrı bir denetçi model inceler; reddedilirse gerekçesini kullanıcıya aktar.

Araçları tek tek çağır, her sonucu değerlendirip sonra devam et. İş bitince kısa ve net cevap ver.

{security}
{summary}"""


class Session:
    def __init__(self, cfg: Config, llm: LlamaClient, sid: str | None = None):
        self.cfg = cfg
        self.llm = llm
        self.id = sid or secrets.token_hex(4)
        self.history: list[dict] = []
        self.summary = ""
        self.taint = Taint()
        self.cache: dict[str, dict] = {}
        self.pending: dict[str, asyncio.Future] = {}
        self.lock = asyncio.Lock()
        self.char_budget = int(cfg["agent"]["max_tool_result_tokens"] * 3.2)

    # ---------------------------------------------------------------- yardımcılar
    def cache_doc(self, url: str, title: str, text: str) -> str:
        doc_id = "d" + secrets.token_hex(3)
        self.cache[doc_id] = {"url": url, "title": title, "text": text}
        if len(self.cache) > 40:  # bellek şişmesin
            self.cache.pop(next(iter(self.cache)))
        return doc_id

    def system_prompt(self) -> str:
        summary = f"\n## Önceki konuşmanın özeti\n{self.summary}" if self.summary else ""
        return SYSTEM_PROMPT.format(
            today=dt.date.today().isoformat(),
            security=SYSTEM_SECURITY_RULES.format(canary=self.taint.canary),
            summary=summary)

    def build_messages(self) -> list[dict]:
        return [{"role": "system", "content": self.system_prompt()}] + self.history

    def resolve_confirm(self, cid: str, approve: bool) -> bool:
        fut = self.pending.pop(cid, None)
        if fut and not fut.done():
            fut.set_result(approve)
            return True
        return False

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{self.id}.json").write_text(json.dumps(
            {"summary": self.summary, "history": self.history,
             "tainted": self.taint.tainted, "suspicious": self.taint.suspicious},
            ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------------------------------------------------------------- döngü
    async def run(self, user_text: str, ctx_factory: Callable[[Emit], T.ToolContext], emit: Emit) -> None:
        async with self.lock:
            self.taint.note_user_text(user_text)
            self.history.append({"role": "user", "content": user_text})
            tctx = ctx_factory(emit)
            acfg = self.cfg["agent"]
            risk = self.cfg["security"]["tool_risk"]
            for step in range(acfg["max_steps"]):
                info = await maybe_compact(self)
                if info:
                    await emit({"type": "compaction", **info})
                try:
                    msg = None
                    async for kind, val in self.llm.chat_stream(
                            self.build_messages(), tools=T.schemas(), temperature=acfg["temperature"]):
                        if kind == "token":
                            await emit({"type": "token", "text": val})
                        elif kind == "reasoning":
                            await emit({"type": "reasoning", "text": val})
                        else:
                            msg = val
                except LLMError as e:
                    await emit({"type": "error", "message": str(e)})
                    return
                self.history.append(msg)
                calls = msg.get("tool_calls") or []
                if not calls:
                    await emit({"type": "done", "steps": step + 1})
                    return
                for call in calls:
                    await self._handle_call(call, tctx, risk, emit)
            await emit({"type": "done", "steps": acfg["max_steps"], "note": "adım sınırına ulaşıldı"})

    async def _handle_call(self, call: dict, tctx: T.ToolContext, risk: dict, emit: Emit) -> None:
        name = call["function"]["name"]
        raw = call["function"]["arguments"]
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
            if not isinstance(args, dict):
                raise ValueError
        except (json.JSONDecodeError, ValueError):
            return self._tool_msg(call, f"Argümanlar geçerli JSON değil: {raw[:200]}. Tekrar dene.")

        await emit({"type": "tool_call", "id": call["id"], "name": name, "args": args})
        verdict, why = self.taint.check_call(name, args, risk.get(name, "dangerous"))
        if verdict == "block":
            await emit({"type": "blocked", "name": name, "reason": why})
            return self._tool_msg(call, f"ENGELLENDİ: {why}. Bu işlemi kullanıcıya bildir.")
        if verdict == "confirm":
            fut = asyncio.get_running_loop().create_future()
            self.pending[call["id"]] = fut
            await emit({"type": "confirm", "id": call["id"], "name": name, "args": args, "reason": why})
            try:
                ok = await asyncio.wait_for(fut, timeout=600)
            except asyncio.TimeoutError:
                ok = False
            if not ok:
                await emit({"type": "tool_result", "id": call["id"], "name": name, "preview": "kullanıcı reddetti"})
                return self._tool_msg(call, "Kullanıcı bu işlemi onaylamadı. Başka bir yol dene veya kullanıcıya sor.")

        out = await T.run_tool(name, tctx, args)
        text = out.text
        flagged = 0
        if out.untrusted:
            sec = self.cfg["security"]
            s = scan(text)
            flagged = s.score
            self.taint.ingest(s, sec["injection_flag_score"])
            if s.score >= sec["injection_block_score"]:
                text = (f"[İÇERİK ENGELLENDİ: {out.source} kaynağı güçlü prompt injection belirtileri içeriyor "
                        f"(skor {s.score}: {s.summary}). İçerik modele gösterilmedi. Başka kaynak dene.]")
            else:
                text = spotlight(text[: self.char_budget + 400], out.source, s)
        await emit({"type": "tool_result", "id": call["id"], "name": name,
                    "preview": text[:300], "injection_score": flagged})
        self._tool_msg(call, text)

    def _tool_msg(self, call: dict, text: str) -> None:
        self.history.append({"role": "tool", "tool_call_id": call["id"], "content": text})
