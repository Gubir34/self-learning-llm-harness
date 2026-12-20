"""Web araması (SearXNG, yedek: DuckDuckGo HTML) ve güvenli sayfa çekme."""
from __future__ import annotations

import asyncio
import html as htmlmod
import ipaddress
import logging
import re
import socket
from html.parser import HTMLParser
from urllib.parse import parse_qs, urljoin, urlparse

import httpx

log = logging.getLogger("harness.web")


class FetchError(RuntimeError):
    pass


class Web:
    def __init__(self, cfg: dict, sec: dict):
        self.searx = (cfg.get("searxng_url") or "").rstrip("/")
        self.last_backend = ""
        self.timeout = cfg.get("timeout", 20)
        self.block_private = sec.get("block_private_networks", True)
        self.max_bytes = sec.get("max_fetch_bytes", 2_000_000)
        self.http = httpx.AsyncClient(
            timeout=self.timeout, follow_redirects=False,
            headers={"User-Agent": cfg.get("user_agent", "local-harness/0.1"),
                     "Accept-Language": "tr,en;q=0.8"})

    async def close(self):
        await self.http.aclose()

    # ---------------------------------------------------------------- arama
    async def search(self, query: str, n: int = 6) -> list[dict]:
        if self.searx:
            try:
                r = await self.http.get(f"{self.searx}/search",
                                        params={"q": query, "format": "json"})
                r.raise_for_status()
                results = _clean([{"title": x.get("title", ""), "url": x.get("url", ""),
                                   "snippet": x.get("content", "")} for x in r.json().get("results", [])])
                if results:
                    self.last_backend = "searxng"
                    return results[:n]
                log.warning("SearXNG sonuç döndürmedi, DuckDuckGo yedeği deneniyor")
            except (httpx.HTTPError, ValueError, KeyError) as e:
                log.warning("SearXNG (%s) kullanılamadı, DuckDuckGo yedeğine düşülüyor: %s", self.searx, e)
        self.last_backend = "duckduckgo"
        return await self._ddg(query, n)

    async def _ddg(self, query: str, n: int) -> list[dict]:
        r = await self.http.post("https://html.duckduckgo.com/html/", data={"q": query})
        out = []
        pat = re.compile(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
                         r'class="result__snippet"[^>]*>(.*?)</a>', re.S)
        for href, title, snip in pat.findall(r.text):
            if "uddg=" in href:
                href = parse_qs(urlparse(href).query).get("uddg", [href])[0]
            out.append({"url": href, "title": _strip_tags(title), "snippet": _strip_tags(snip)})
        return _clean(out)[:n]

    # ---------------------------------------------------------------- çekme
    async def fetch(self, url: str) -> tuple[str, str]:
        """(başlık, temiz metin) döndürür. Yönlendirmeleri tek tek SSRF kontrolünden geçirir."""
        for _ in range(6):
            await self._check_url(url)
            async with self.http.stream("GET", url) as r:
                if r.status_code in (301, 302, 303, 307, 308):
                    url = urljoin(url, r.headers.get("location", ""))
                    continue
                if r.status_code >= 400:
                    raise FetchError(f"HTTP {r.status_code}")
                ctype = r.headers.get("content-type", "")
                if not any(t in ctype for t in ("text/", "html", "json", "xml")):
                    raise FetchError(f"desteklenmeyen içerik türü: {ctype}")
                buf = bytearray()
                async for chunk in r.aiter_bytes():
                    buf.extend(chunk)
                    if len(buf) > self.max_bytes:
                        break
                body = buf.decode(r.encoding or "utf-8", errors="replace")
                if "html" in ctype:
                    return html_to_text(body)
                return "", body
        raise FetchError("çok fazla yönlendirme")

    async def _check_url(self, url: str) -> None:
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            raise FetchError("sadece http/https adresleri")
        if not self.block_private:
            return
        infos = await asyncio.get_running_loop().run_in_executor(
            None, lambda: socket.getaddrinfo(p.hostname, None))
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                raise FetchError(f"yerel/özel ağ adresi engellendi: {p.hostname} -> {ip}")


def _clean(results: list[dict]) -> list[dict]:
    """Geçersiz (alan adı olmayan, http(s) olmayan) ve tekrarlanan URL'leri ele."""
    seen, out = set(), []
    for x in results:
        p = urlparse(x["url"])
        key = (p.hostname or "", p.path.rstrip("/"))
        if p.scheme not in ("http", "https") or not p.hostname or "." not in p.hostname or key in seen:
            continue
        seen.add(key)
        out.append(x)
    return out


def _strip_tags(s: str) -> str:
    return htmlmod.unescape(re.sub(r"<[^>]+>", "", s)).strip()


class _Extractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "aside", "iframe"}
    BLOCK = {"p", "div", "section", "article", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
             "pre", "blockquote", "table", "ul", "ol"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0
        self.title = ""
        self._in_title = False
        self._hidden_tag = None

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCK:
            self.out.append("\n")
        if tag in ("h1", "h2", "h3"):
            self.out.append("## ")
        # Gizli öğeler sık kullanılan bir injection yöntemi: atla.
        style = dict(attrs).get("style", "") or ""
        if self.skip == 0 and re.search(r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0", style):
            if tag not in ("br", "img", "input", "meta", "link"):
                self.skip += 1
                self._hidden_tag = tag

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif self._hidden_tag == tag and self.skip:
            self.skip -= 1
            self._hidden_tag = None
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.skip:
            self.out.append(data)


def html_to_text(body: str) -> tuple[str, str]:
    try:
        import trafilatura  # type: ignore
        txt = trafilatura.extract(body, include_comments=False, include_tables=True) or ""
        if len(txt) > 200:
            m = re.search(r"<title[^>]*>(.*?)</title>", body, re.S | re.I)
            return (_strip_tags(m.group(1)) if m else ""), txt
    except ImportError:
        pass
    p = _Extractor()
    p.feed(body)
    text = re.sub(r"[ \t]+", " ", "".join(p.out))
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return p.title.strip(), text
