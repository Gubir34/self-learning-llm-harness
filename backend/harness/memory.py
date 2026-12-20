"""RAG belleği: SQLite (FTS5/BM25) + numpy vektör araması, RRF ile birleştirme.

Harici vektör DB yok; ~100k parçaya kadar numpy ile tam tarama yeterince hızlı
ve VRAM kullanmaz. Her kaydın kaynağı, tarihi ve güven skoru tutulur; yanlış
öğrenilen bir şey `forget_source()` ile geri alınabilir.
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

import numpy as np

from .llm import LlamaClient

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(
  id INTEGER PRIMARY KEY, topic TEXT, source TEXT, title TEXT,
  trust REAL, added_at REAL, job_id TEXT);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY, doc_id INTEGER REFERENCES docs(id) ON DELETE CASCADE,
  text TEXT, emb BLOB);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='id',
  tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE TABLE IF NOT EXISTS recall_stats(topic TEXT PRIMARY KEY, hits INTEGER DEFAULT 0);
"""


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > size:  # çok uzun paragrafı böl
            chunks.append((cur + "\n" + p[:size]).strip() if cur else p[:size])
            cur = ""
            p = p[size - overlap:]
        if len(cur) + len(p) + 1 > size and cur:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n" + p
        else:
            cur = (cur + "\n" + p).strip()
    if cur:
        chunks.append(cur)
    return chunks


class Memory:
    def __init__(self, db_path: Path, embedder: LlamaClient | None):
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self.embedder = embedder
        self._mat: np.ndarray | None = None
        self._ids: np.ndarray | None = None

    # ---------------------------------------------------------------- yazma
    async def add(self, text: str, *, topic: str, source: str, title: str = "",
                  trust: float = 0.5, job_id: str | None = None) -> int:
        chunks = chunk_text(text)
        if not chunks:
            return 0
        embs = await self._embed(chunks)
        cur = self.db.execute(
            "INSERT INTO docs(topic, source, title, trust, added_at, job_id) VALUES (?,?,?,?,?,?)",
            (topic.lower().strip(), source, title, trust, time.time(), job_id))
        doc_id = cur.lastrowid
        for c, e in zip(chunks, embs):
            self.db.execute("INSERT INTO chunks(doc_id, text, emb) VALUES (?,?,?)",
                            (doc_id, c, None if e is None else e.astype(np.float32).tobytes()))
        self.db.commit()
        self._mat = None
        return len(chunks)

    def forget_source(self, source: str) -> int:
        n = self.db.execute("DELETE FROM docs WHERE source=?", (source,)).rowcount
        self.db.commit()
        self._mat = None
        return n

    def forget_job(self, job_id: str) -> int:
        n = self.db.execute("DELETE FROM docs WHERE job_id=?", (job_id,)).rowcount
        self.db.commit()
        self._mat = None
        return n

    # ---------------------------------------------------------------- okuma
    async def search(self, query: str, k: int = 5, topic: str | None = None) -> list[dict]:
        if topic:
            self.db.execute("INSERT INTO recall_stats(topic, hits) VALUES (?,1) "
                            "ON CONFLICT(topic) DO UPDATE SET hits=hits+1", (topic.lower().strip(),))
            self.db.commit()
        ranks: dict[int, float] = {}
        # BM25
        fts_q = " OR ".join(f'"{w}"' for w in re.findall(r"\w{2,}", query)[:12])
        if fts_q:
            rows = self.db.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 30",
                (fts_q,)).fetchall()
            for r, (cid,) in enumerate(rows):
                ranks[cid] = ranks.get(cid, 0) + 1 / (60 + r)
        # Vektör
        qv = (await self._embed([query]))[0]
        if qv is not None:
            mat, ids = self._matrix()
            if mat is not None and len(ids):
                sims = mat @ (qv / (np.linalg.norm(qv) + 1e-9))
                for r, i in enumerate(np.argsort(-sims)[:30]):
                    cid = int(ids[i])
                    ranks[cid] = ranks.get(cid, 0) + 1 / (60 + r)
        top = sorted(ranks, key=ranks.get, reverse=True)[:k]
        out = []
        for cid in top:
            row = self.db.execute(
                "SELECT c.text, d.source, d.title, d.trust, d.topic, d.added_at FROM chunks c "
                "JOIN docs d ON d.id=c.doc_id WHERE c.id=?", (cid,)).fetchone()
            if row:
                out.append(dict(zip(("text", "source", "title", "trust", "topic", "added_at"), row)))
        return out

    def topic_stats(self, topic: str) -> dict:
        t = topic.lower().strip()
        hits = self.db.execute("SELECT hits FROM recall_stats WHERE topic=?", (t,)).fetchone()
        n_docs, n_chars = self.db.execute(
            "SELECT COUNT(DISTINCT d.id), COALESCE(SUM(LENGTH(c.text)),0) FROM docs d "
            "JOIN chunks c ON c.doc_id=d.id WHERE d.topic=?", (t,)).fetchone()
        return {"recall_hits": hits[0] if hits else 0, "docs": n_docs, "chars": n_chars}

    def topic_texts(self, topic: str) -> list[tuple[str, str]]:
        rows = self.db.execute(
            "SELECT d.source, GROUP_CONCAT(c.text, '\n') FROM docs d JOIN chunks c ON c.doc_id=d.id "
            "WHERE d.topic=? GROUP BY d.id", (topic.lower().strip(),)).fetchall()
        return [(s, t) for s, t in rows]

    # ---------------------------------------------------------------- iç
    async def _embed(self, texts: list[str]) -> list[np.ndarray | None]:
        if not self.embedder:
            return [None] * len(texts)
        try:
            vs = await self.embedder.embed(texts)
            return [np.asarray(v, dtype=np.float32) for v in vs]
        except Exception:
            return [None] * len(texts)  # embedding sunucusu yoksa sadece BM25

    def _matrix(self):
        if self._mat is None:
            rows = self.db.execute("SELECT id, emb FROM chunks WHERE emb IS NOT NULL").fetchall()
            if not rows:
                return None, []
            ids = np.array([r[0] for r in rows])
            mat = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
            mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
            self._mat, self._ids = mat, ids
        return self._mat, self._ids
