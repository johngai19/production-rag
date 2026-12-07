#!/usr/bin/env python3
"""设备知识库检索服务（第 14 章）。

文件型索引存储：每个索引版本一个目录，current.txt 是指向现行版本的指针。
- versions/v1/docs.json     文档原文与 content_hash
- versions/v1/chunks.json   块文本与所属文档
- versions/v1/vectors.npy   块向量（与 chunks.json 同序）
- versions/v1/meta.json     版本元数据（模型、切分参数、块数、文档数）
- embedding_cache.json      嵌入缓存：文本哈希 -> 向量（全部版本共用）

启动：uvicorn rag_service:app --port 8414
环境变量：RAG_STORE（存储目录，默认 ./rag_store）、RAG_MODEL（默认 BAAI/bge-m3）
"""
import hashlib
import json
import os
import re
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

STORE = Path(os.environ.get("RAG_STORE", "./rag_store"))
MODEL_NAME = os.environ.get("RAG_MODEL", "BAAI/bge-m3")
CHUNK_SIZE, CHUNK_OVERLAP = 400, 80

_lock = threading.Lock()
_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_fixed(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i:i + size])
        i += max(1, size - overlap)
    return [c for c in chunks if c.strip()]


# ---------------- 嵌入缓存 ----------------

class EmbeddingCache:
    """以文本内容的 SHA-256 为键的嵌入缓存，落盘为 JSON，随服务重启保留。"""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, list[float]] = {}
        if path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8"))
        self.hits = 0
        self.misses = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs: list[np.ndarray | None] = [None] * len(texts)
        todo, todo_idx = [], []
        for i, t in enumerate(texts):
            h = content_hash(t)
            if h in self.data:
                vecs[i] = np.array(self.data[h], dtype=np.float32)
                self.hits += 1
            else:
                todo.append(t)
                todo_idx.append(i)
                self.misses += 1
        if todo:
            new = get_model().encode(todo, normalize_embeddings=True, show_progress_bar=False)
            for j, i in enumerate(todo_idx):
                v = np.asarray(new[j], dtype=np.float32)
                vecs[i] = v
                self.data[content_hash(texts[i])] = v.tolist()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data), encoding="utf-8")
        return np.vstack(vecs)


# ---------------- 索引版本 ----------------

class IndexVersion:
    def __init__(self, root: Path):
        self.root = root
        self.docs: dict[str, dict] = {}
        self.chunks: list[dict] = []
        self.vectors: np.ndarray | None = None
        self.meta: dict = {}
        self.load()

    def load(self) -> None:
        if (self.root / "docs.json").exists():
            self.docs = json.loads((self.root / "docs.json").read_text(encoding="utf-8"))
            self.chunks = json.loads((self.root / "chunks.json").read_text(encoding="utf-8"))
            self.vectors = np.load(self.root / "vectors.npy")
            self.meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "docs.json").write_text(json.dumps(self.docs, ensure_ascii=False, indent=2), encoding="utf-8")
        (self.root / "chunks.json").write_text(json.dumps(self.chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.vectors is not None:
            np.save(self.root / "vectors.npy", self.vectors)
        self.meta.update({"model": MODEL_NAME, "chunk_size": CHUNK_SIZE,
                          "n_docs": len(self.docs), "n_chunks": len(self.chunks)})
        (self.root / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def upsert_doc(self, doc_id: str, text: str, cache: EmbeddingCache) -> dict:
        """新增或修改一篇文档：删旧块、切新块、嵌入（走缓存）、写入。按文档为单位完成。"""
        h = content_hash(text)
        if doc_id in self.docs and self.docs[doc_id]["hash"] == h:
            return {"doc_id": doc_id, "changed": False, "chunks": self.docs[doc_id]["n_chunks"]}
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        new_chunks = chunk_fixed(text)
        new_vecs = cache.embed(new_chunks)
        self.chunks = [self.chunks[i] for i in keep] + \
            [{"doc_id": doc_id, "text": c} for c in new_chunks]
        base = self.vectors[keep] if self.vectors is not None and len(keep) else None
        self.vectors = np.vstack([base, new_vecs]) if base is not None else new_vecs
        self.docs[doc_id] = {"text": text, "hash": h, "n_chunks": len(new_chunks)}
        self.save()
        return {"doc_id": doc_id, "changed": True, "chunks": len(new_chunks)}

    def delete_doc(self, doc_id: str) -> bool:
        if doc_id not in self.docs:
            return False
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if self.vectors is not None else None
        del self.docs[doc_id]
        self.save()
        return True

    def search(self, query: str, k: int, cache: EmbeddingCache) -> list[dict]:
        if self.vectors is None or not len(self.chunks):
            return []
        qv = cache.embed([query])[0]
        scores = self.vectors @ qv
        order = np.argsort(-scores)
        out, seen = [], set()
        for i in order:
            d = self.chunks[int(i)]["doc_id"]
            if d in seen:
                continue
            seen.add(d)
            out.append({"doc_id": d, "score": round(float(scores[int(i)]), 4),
                        "chunk": self.chunks[int(i)]["text"][:200]})
            if len(out) >= k:
                break
        return out


def current_version_name() -> str:
    p = STORE / "current.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else "v1"


def load_current() -> IndexVersion:
    return IndexVersion(STORE / "versions" / current_version_name())


def set_current(name: str) -> None:
    STORE.mkdir(parents=True, exist_ok=True)
    (STORE / "current.txt").write_text(name, encoding="utf-8")


def list_versions() -> list[str]:
    vdir = STORE / "versions"
    if not vdir.exists():
        return []
    return sorted((p.name for p in vdir.iterdir() if p.is_dir()),
                  key=lambda s: int(re.sub(r"\D", "", s) or 0))


cache = EmbeddingCache(STORE / "embedding_cache.json")
app = FastAPI(title="设备知识库检索服务")


class SearchIn(BaseModel):
    q: str
    k: int = 5


class DocIn(BaseModel):
    text: str


class SwitchIn(BaseModel):
    version: str


@app.get("/health")
def health():
    cur = current_version_name()
    idx = load_current()
    return {"status": "ok", "version": cur, "versions": list_versions(),
            "n_docs": len(idx.docs), "n_chunks": len(idx.chunks),
            "cache": {"entries": len(cache.data), "hits": cache.hits, "misses": cache.misses}}


@app.post("/search")
def search(body: SearchIn):
    with _lock:
        idx = load_current()
        return {"version": current_version_name(), "results": idx.search(body.q, body.k, cache)}


@app.get("/docs")
def list_docs():
    idx = load_current()
    return {"version": current_version_name(),
            "docs": {d: {"hash": v["hash"][:12], "n_chunks": v["n_chunks"]} for d, v in idx.docs.items()}}


@app.post("/docs/{doc_id}")
def add_doc(doc_id: str, body: DocIn):
    with _lock:
        idx = load_current()
        if doc_id in idx.docs:
            raise HTTPException(409, "doc exists; use PUT to modify")
        return idx.upsert_doc(doc_id, body.text, cache)


@app.put("/docs/{doc_id}")
def modify_doc(doc_id: str, body: DocIn):
    with _lock:
        idx = load_current()
        if doc_id not in idx.docs:
            raise HTTPException(404, "doc not found")
        return idx.upsert_doc(doc_id, body.text, cache)


@app.delete("/docs/{doc_id}")
def delete_doc(doc_id: str):
    with _lock:
        idx = load_current()
        if not idx.delete_doc(doc_id):
            raise HTTPException(404, "doc not found")
        return {"doc_id": doc_id, "deleted": True,
                "n_docs": len(idx.docs), "n_chunks": len(idx.chunks)}


@app.post("/admin/rebuild")
def rebuild():
    """全量重建为新版本：从现行版本的文档全集重新切分嵌入，写入新目录，不动现行指针。"""
    with _lock:
        src = load_current()
        versions = list_versions()
        last = int(re.sub(r"\D", "", versions[-1])) if versions else 0
        nxt = f"v{last + 1}"
        new = IndexVersion(STORE / "versions" / nxt)
        new.docs, new.chunks, new.vectors = {}, [], None
        for doc_id, v in src.docs.items():
            new.upsert_doc(doc_id, v["text"], cache)
        return {"built": nxt, "n_docs": len(new.docs), "n_chunks": len(new.chunks),
                "current": current_version_name()}


@app.post("/admin/switch")
def switch(body: SwitchIn):
    with _lock:
        if body.version not in list_versions():
            raise HTTPException(404, "version not found")
        old = current_version_name()
        set_current(body.version)
        return {"from": old, "to": body.version}


@app.post("/admin/rollback")
def rollback():
    with _lock:
        versions = list_versions()
        cur = current_version_name()
        earlier = [v for v in versions if v != cur]
        if not earlier:
            raise HTTPException(400, "no other version")
        set_current(earlier[-1])
        return {"from": cur, "to": earlier[-1]}
