"""llama.cpp `llama-server` istemcisi (OpenAI uyumlu uç noktalar + /tokenize).

Tool calling için sunucu `--jinja` ile başlatılmalı. Küçük modeller bazen araç
çağrısını yapılandırılmış alan yerine düz metin olarak (`<tool_call>{...}</tool_call>`)
yazar; bunu da yakalayıp normal araç çağrısına çeviriyoruz.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, AsyncIterator

import httpx

_TOOLCALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class LLMError(RuntimeError):
    pass


class LlamaClient:
    def __init__(self, base_url: str, timeout: float = 600.0):
        self.base = base_url.rstrip("/")
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0))

    async def close(self) -> None:
        await self.http.aclose()

    async def health(self) -> bool:
        try:
            r = await self.http.get(f"{self.base}/health", timeout=3)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    # ------------------------------------------------------------------ tokens
    async def count_tokens(self, text: str) -> int:
        try:
            r = await self.http.post(f"{self.base}/tokenize", json={"content": text}, timeout=30)
            r.raise_for_status()
            return len(r.json()["tokens"])
        except (httpx.HTTPError, KeyError, ValueError):
            return int(len(text) / 3.2) + 1  # kaba tahmin (Türkçe için ~3.2 karakter/token)

    async def count_messages(self, messages: list[dict]) -> int:
        # Şablon ek yükü için mesaj başına ~6 token ekle.
        text = "\n".join(_message_text(m) for m in messages)
        return await self.count_tokens(text) + 6 * len(messages)

    # ------------------------------------------------------------------ chat
    def _payload(self, messages, tools, temperature, max_tokens, stream, json_schema, no_think):
        p: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "stream": stream,
            "cache_prompt": True,  # llama.cpp: önceki prefix'in KV cache'ini yeniden kullan
        }
        if max_tokens:
            p["max_tokens"] = max_tokens
        if tools:
            p["tools"] = tools
            p["tool_choice"] = "auto"
            p["parallel_tool_calls"] = False  # küçük modeller paralel çağrıda bozuluyor
        if json_schema:
            p["response_format"] = {"type": "json_schema",
                                    "json_schema": {"name": "out", "schema": json_schema}}
        if no_think:
            p["chat_template_kwargs"] = {"enable_thinking": False}
        return p

    async def chat(self, messages: list[dict], *, tools=None, temperature=0.2, max_tokens=None,
                   json_schema=None, no_think=False) -> dict:
        p = self._payload(messages, tools, temperature, max_tokens, False, json_schema, no_think)
        try:
            r = await self.http.post(f"{self.base}/v1/chat/completions", json=p)
        except httpx.HTTPError as e:
            raise LLMError(f"llama-server'a ulaşılamadı ({self.base}): {e}") from e
        if r.status_code != 200:
            raise LLMError(f"llama-server {r.status_code}: {r.text[:400]}")
        msg = r.json()["choices"][0]["message"]
        return _normalize(msg)

    async def chat_json(self, messages: list[dict], schema: dict, **kw) -> dict:
        msg = await self.chat(messages, json_schema=schema, **kw)
        txt = (msg.get("content") or "").strip()
        try:
            return json.loads(txt)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", txt, re.S)
            if m:
                return json.loads(m.group(0))
            raise LLMError(f"Model geçerli JSON döndürmedi: {txt[:300]}")

    async def chat_stream(self, messages: list[dict], *, tools=None, temperature=0.4,
                          max_tokens=None) -> AsyncIterator[tuple[str, Any]]:
        """("token", str) / ("reasoning", str) olaylarını, en sonda ("message", dict) verir."""
        p = self._payload(messages, tools, temperature, max_tokens, True, None, False)
        content: list[str] = []
        reasoning: list[str] = []
        calls: dict[int, dict] = {}
        try:
            async with self.http.stream("POST", f"{self.base}/v1/chat/completions", json=p) as r:
                if r.status_code != 200:
                    body = (await r.aread()).decode(errors="replace")
                    raise LLMError(f"llama-server {r.status_code}: {body[:400]}")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if not chunk.get("choices"):
                        continue
                    delta = chunk["choices"][0].get("delta") or {}
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                        yield "reasoning", delta["reasoning_content"]
                    if delta.get("content"):
                        content.append(delta["content"])
                        yield "token", delta["content"]
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0),
                                                {"id": "", "name": "", "arguments": ""})
                        slot["id"] = tc.get("id") or slot["id"]
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
        except httpx.HTTPError as e:
            raise LLMError(f"llama-server'a ulaşılamadı ({self.base}): {e}") from e

        msg = {"role": "assistant", "content": "".join(content)}
        if calls:
            msg["tool_calls"] = [
                {"id": c["id"] or _id(), "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                for _, c in sorted(calls.items())
            ]
        yield "message", _normalize(msg)

    # ------------------------------------------------------------------ embeddings
    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 16):
            batch = texts[i:i + 16]
            r = await self.http.post(f"{self.base}/v1/embeddings",
                                     json={"input": batch, "encoding_format": "float"})
            if r.status_code != 200:
                raise LLMError(f"embedding sunucusu {r.status_code}: {r.text[:300]}")
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in data)
        return out


def _id() -> str:
    return "call_" + uuid.uuid4().hex[:12]


def _message_text(m: dict) -> str:
    parts = [m.get("content") or ""]
    for tc in m.get("tool_calls") or []:
        parts.append(tc["function"]["name"] + tc["function"]["arguments"])
    return "\n".join(parts)


def _normalize(msg: dict) -> dict:
    """Düz metin içine yazılmış araç çağrılarını yapılandırılmış hale getir."""
    out = {"role": "assistant", "content": msg.get("content") or ""}
    calls = list(msg.get("tool_calls") or [])
    if not calls and "<tool_call>" in out["content"]:
        for m in _TOOLCALL_RE.finditer(out["content"]):
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            args = obj.get("arguments", obj.get("parameters", {}))
            calls.append({"id": _id(), "type": "function",
                          "function": {"name": obj.get("name", ""),
                                       "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
        out["content"] = _TOOLCALL_RE.sub("", out["content"]).strip()
    if calls:
        for c in calls:
            c.setdefault("id", _id())
            c["id"] = c["id"] or _id()
            c.setdefault("type", "function")
        out["tool_calls"] = calls
    return out
