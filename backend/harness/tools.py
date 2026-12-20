"""Ajanın araçları. Her araç bir ToolOutput döndürür; `untrusted=True` olan çıktılar
ajan tarafından taranır ve «DIŞ-VERİ» bloğuna sarılır."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from .security import scan

if TYPE_CHECKING:
    from .agent import Session
    from .learning.pipeline import LearningPipeline
    from .memory import Memory
    from .web import Web


@dataclass
class ToolOutput:
    text: str
    untrusted: bool = False
    source: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class ToolContext:
    session: "Session"
    memory: "Memory"
    web: "Web"
    learning: "LearningPipeline"
    workspace: Path
    emit: Callable[[dict], Awaitable[None]]


Tool = Callable[..., Awaitable[ToolOutput]]
REGISTRY: dict[str, tuple[dict, Tool]] = {}


def tool(name: str, description: str, params: dict, required: list[str] | None = None):
    schema = {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": params, "required": required or list(params)}}}

    def deco(fn: Tool) -> Tool:
        REGISTRY[name] = (schema, fn)
        return fn
    return deco


def schemas(enabled: list[str] | None = None) -> list[dict]:
    return [s for n, (s, _) in REGISTRY.items() if enabled is None or n in enabled]


def _safe_path(ws: Path, p: str) -> Path:
    full = (ws / p).resolve()
    if full != ws and ws not in full.parents:
        raise PermissionError(f"çalışma klasörü dışına erişim engellendi: {p}")
    return full


# ------------------------------------------------------------------- web
@tool("web_search", "İnternette arama yapar; başlık, URL ve kısa özet döndürür.",
      {"query": {"type": "string", "description": "arama sorgusu"}})
async def web_search(ctx: ToolContext, query: str) -> ToolOutput:
    results = await ctx.web.search(query)
    ctx.session.taint.note_search_results([r["url"] for r in results])
    if not results:
        return ToolOutput("Sonuç bulunamadı.")
    lines = [f"[{i+1}] {r['title']}\n    {r['url']}\n    {r['snippet'][:300]}" for i, r in enumerate(results)]
    return ToolOutput("\n".join(lines), untrusted=True, source=f"arama:{query}")


@tool("fetch_url", "Bir web sayfasını açar ve okunabilir metnini döndürür. Uzun sayfalar parça parça "
      "gelir; devamı için read_cached kullan.",
      {"url": {"type": "string"}})
async def fetch_url(ctx: ToolContext, url: str) -> ToolOutput:
    title, text = await ctx.web.fetch(url)
    doc_id = ctx.session.cache_doc(url, title, text)
    return _cached_slice(ctx, doc_id, 0)


@tool("read_cached", "Daha önce açılmış uzun bir sayfanın devamını okur.",
      {"doc_id": {"type": "string"}, "offset": {"type": "integer", "description": "karakter konumu"}})
async def read_cached(ctx: ToolContext, doc_id: str, offset: int = 0) -> ToolOutput:
    return _cached_slice(ctx, doc_id, int(offset))


def _cached_slice(ctx: ToolContext, doc_id: str, offset: int) -> ToolOutput:
    doc = ctx.session.cache.get(doc_id)
    if not doc:
        return ToolOutput(f"önbellekte {doc_id} yok")
    limit = ctx.session.char_budget
    part = doc["text"][offset:offset + limit]
    end = offset + len(part)
    tail = (f"\n\n[{end}/{len(doc['text'])} karakter. Devamı: read_cached(doc_id=\"{doc_id}\", offset={end})]"
            if end < len(doc["text"]) else "\n\n[sayfanın sonu]")
    head = f"doc_id={doc_id} başlık={doc['title']!r}\n"
    return ToolOutput(head + part + tail, untrusted=True, source=doc["url"])


# ------------------------------------------------------------------- bellek
@tool("recall", "Kalıcı bellekte (RAG) bilgi arar. Daha önce öğrenilmiş konular için önce bunu dene.",
      {"query": {"type": "string"}, "topic": {"type": "string", "description": "isteğe bağlı konu etiketi"}},
      required=["query"])
async def recall(ctx: ToolContext, query: str, topic: str | None = None) -> ToolOutput:
    hits = await ctx.memory.search(query, k=5, topic=topic)
    if not hits:
        return ToolOutput("Bellekte ilgili kayıt yok.")
    parts = [f"--- kaynak: {h['source']} (güven {h['trust']:.2f}, konu {h['topic']})\n{h['text']}" for h in hits]
    return ToolOutput("\n".join(parts), untrusted=True, source="bellek")


@tool("remember", "Kısa bir notu kalıcı belleğe yazar (kullanıcı tercihi, önemli bir sonuç vb.). "
      "Web'den büyük miktarda bilgi öğrenmek için request_learning kullan.",
      {"topic": {"type": "string"}, "text": {"type": "string"}})
async def remember(ctx: ToolContext, topic: str, text: str) -> ToolOutput:
    if len(text) > 4000:
        return ToolOutput("Not çok uzun (en fazla 4000 karakter). Büyük içerik için request_learning kullan.")
    s = scan(text)
    if s.score >= 3:
        return ToolOutput(f"Reddedildi: not injection belirtileri içeriyor ({s.summary}).")
    n = await ctx.memory.add(text, topic=topic, source=f"oturum:{ctx.session.id}", trust=0.5)
    return ToolOutput(f"Belleğe yazıldı ({n} parça, konu={topic}).")


@tool("request_learning",
      "Kendini geliştirme isteği: bir konuyu kalıcı olarak öğrenmek istediğinde çağır. Kaynak URL'leri ver. "
      "Ayrı bir denetçi model isteği inceler ve RAG'e eklemeye, LoRA ile sürekli ön eğitime (CPT) "
      "veya reddetmeye karar verir.",
      {"topic": {"type": "string", "description": "kısa konu adı, ör. 'rust async'"},
       "reason": {"type": "string", "description": "neden öğrenmek istiyorsun, hangi eksikliği gideriyor"},
       "urls": {"type": "array", "items": {"type": "string"}, "description": "kaynak sayfalar"},
       "preferred": {"type": "string", "enum": ["auto", "rag", "cpt"]}},
      required=["topic", "reason", "urls"])
async def request_learning(ctx: ToolContext, topic: str, reason: str, urls: list[str],
                           preferred: str = "auto") -> ToolOutput:
    job = await ctx.learning.submit(topic=topic, reason=reason, urls=urls, preferred=preferred,
                                    session=ctx.session, emit=ctx.emit)
    return ToolOutput(json.dumps(job.public(), ensure_ascii=False, indent=1))


# ------------------------------------------------------------------- dosyalar
@tool("list_files", "Çalışma klasöründeki dosyaları listeler.", {"path": {"type": "string"}}, required=[])
async def list_files(ctx: ToolContext, path: str = ".") -> ToolOutput:
    p = _safe_path(ctx.workspace, path)
    items = sorted(p.iterdir()) if p.is_dir() else []
    return ToolOutput("\n".join(f"{'d' if i.is_dir() else 'f'} {i.relative_to(ctx.workspace)}" for i in items[:300]) or "(boş)")


@tool("read_file", "Çalışma klasöründen bir dosya okur.", {"path": {"type": "string"}})
async def read_file(ctx: ToolContext, path: str) -> ToolOutput:
    p = _safe_path(ctx.workspace, path)
    text = p.read_text(encoding="utf-8", errors="replace")
    doc_id = ctx.session.cache_doc(f"file:{path}", path, text)
    out = _cached_slice(ctx, doc_id, 0)
    return out


@tool("write_file", "Çalışma klasörüne dosya yazar (üzerine yazar).",
      {"path": {"type": "string"}, "content": {"type": "string"}})
async def write_file(ctx: ToolContext, path: str, content: str) -> ToolOutput:
    p = _safe_path(ctx.workspace, path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return ToolOutput(f"{len(content)} karakter yazıldı: {path}")


@tool("bash", "Çalışma klasöründe kabuk komutu çalıştırır (60 sn zaman aşımı). Her çağrı kullanıcı onayı ister.",
      {"command": {"type": "string"}})
async def bash(ctx: ToolContext, command: str) -> ToolOutput:
    proc = await asyncio.create_subprocess_shell(
        command, cwd=ctx.workspace, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=60)
    except asyncio.TimeoutError:
        proc.kill()
        return ToolOutput("zaman aşımı (60 sn)")
    text = out.decode(errors="replace")
    # Komut çıktısı dış kaynaklı olabilir (curl vb.), güvenilmez say.
    return ToolOutput(f"çıkış kodu {proc.returncode}\n{text[-6000:]}", untrusted=True, source="bash")


async def run_tool(name: str, ctx: ToolContext, args: dict[str, Any]) -> ToolOutput:
    if name not in REGISTRY:
        return ToolOutput(f"bilinmeyen araç: {name}. Mevcut araçlar: {', '.join(REGISTRY)}")
    _, fn = REGISTRY[name]
    try:
        return await fn(ctx, **args)
    except TypeError as e:
        return ToolOutput(f"argüman hatası: {e}")
    except Exception as e:  # araç hatası modele geri bildirilir, döngü kırılmaz
        return ToolOutput(f"hata: {type(e).__name__}: {e}")
