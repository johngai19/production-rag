"""检索服务（FastAPI）。

端点：
    POST   /search              {"q": ..., "k": 5} → {"version", "results"}，k 为文档数
    GET    /docs                全部文档编号与内容哈希（前 12 位），供对账
    POST   /docs/{doc_id}       新增；已存在返回 409
    PUT    /docs/{doc_id}       修改（有则改、无则建）；可带 source_version 防乱序
    DELETE /docs/{doc_id}       删除；不存在返回 404
    POST   /admin/rebuild       以现行版本的文档全集构建新版本，不动指针
    POST   /admin/switch        {"version": "vN"} 切换指针
    POST   /admin/rollback      指针改回现行之外编号最大的就绪版本
    GET    /health              索引状态：现行版本、计数、缓存统计；现行版本损坏时为 degraded

运行期配置读环境变量：RAG_STORE（存储目录）、RAG_MODEL（嵌入模型）。索引期配置（模型、切分、
规范化）写进每个版本的 meta.json，只能通过重建新版本改变。必须单进程运行（--workers 1）：
索引状态、写锁与缓存计数都在进程内。
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .store import CorruptVersion, EmbeddingCache, IndexVersion, VersionStore, content_hash

STORE = Path(os.environ.get("RAG_STORE", "./rag_store"))
MODEL = os.environ.get("RAG_MODEL", "BAAI/bge-m3")

app = FastAPI(title="production-rag 检索服务", docs_url="/apidocs", redoc_url=None)   # /docs 留给文档清单端点
store = VersionStore(STORE)
_model = None
LOG: list[dict] = []          # 请求级留痕（示例中放内存，生产写按天滚动的日志文件）


def _encode(texts: list[str]) -> np.ndarray:
    global _model
    if _model is None:                     # 懒加载：健康检查不依赖模型是否已加载
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL)
    return _model.encode(texts, normalize_embeddings=True, batch_size=16)


cache = EmbeddingCache(STORE / "embedding_cache.json", MODEL, _encode)


class Query(BaseModel):
    q: str
    k: int = 5


class DocBody(BaseModel):
    text: str
    source_version: int | None = None


class SwitchBody(BaseModel):
    version: str


def _current() -> IndexVersion:
    name = store.current_name()
    if name is None and not store.list_versions():
        return IndexVersion("v1")                       # 首次启动：空的 v1
    if not name:
        raise HTTPException(503, "版本指针缺失或非法，需人工指定版本")
    try:
        return IndexVersion.load(store.vdir(name))
    except CorruptVersion as e:
        raise HTTPException(503, f"现行版本不可用：{e}") from e


def _log(endpoint: str, **kw) -> None:
    LOG.append({"id": str(uuid.uuid4()), "endpoint": endpoint, "t": time.strftime("%H:%M:%S"), **kw})


@app.get("/health")
def health():
    name = store.current_name()
    info = {"versions": store.list_versions(), "cache": {"entries": len(cache.data), "hits": cache.hits,
                                                         "misses": cache.misses, "load_error": cache.load_error}}
    try:
        v = _current()
    except HTTPException as e:
        return {"status": "degraded", "version": name, "reason": e.detail, **info}
    return {"status": "ok", "version": v.name, "n_docs": len(v.docs), "n_chunks": len(v.chunks), **info}


@app.post("/search")
def search(body: Query):
    t0 = time.perf_counter()
    with store.lock:
        v = _current()
        m0 = cache.misses
        qv = cache.embed([body.q])[0]
        res = v.search(qv, body.k)
    _log("search", version=v.name, docs=[r["doc_id"] for r in res], ms=round((time.perf_counter() - t0) * 1000, 1),
         cache_miss=cache.misses - m0)
    return {"version": v.name, "results": res}


@app.get("/docs")
def list_docs():
    with store.lock:
        v = _current()
    return {"version": v.name, "docs": {d: r["hash"][:12] for d, r in v.docs.items()}}


def _write(doc_id: str, body: DocBody, mode: str):
    t0, m0 = time.perf_counter(), cache.misses
    with store.lock:
        v = _current()
        if mode == "create" and doc_id in v.docs:
            raise HTTPException(409, "doc exists; use PUT to modify")
        r = v.upsert_doc(doc_id, body.text, cache, body.source_version)
        if r["changed"] or body.source_version is not None:
            v.save(store.vdir(v.name), MODEL)
            if store.current_name() is None:
                store.set_current(v.name)
    _log(mode, version=v.name, doc_id=doc_id, hash=content_hash(body.text)[:12],
         ms=round((time.perf_counter() - t0) * 1000, 1), cache_miss=cache.misses - m0, **r)
    return {"version": v.name, **r}


@app.post("/docs/{doc_id}")
def create_doc(doc_id: str, body: DocBody):
    return _write(doc_id, body, "create")


@app.put("/docs/{doc_id}")
def put_doc(doc_id: str, body: DocBody):
    return _write(doc_id, body, "put")


@app.delete("/docs/{doc_id}")
def delete_doc(doc_id: str):
    with store.lock:
        v = _current()
        if doc_id not in v.docs:
            raise HTTPException(404, "doc not found")
        v.delete_doc(doc_id)
        v.save(store.vdir(v.name), MODEL)
    _log("delete", version=v.name, doc_id=doc_id)
    return {"deleted": True, "n_docs": len(v.docs), "n_chunks": len(v.chunks)}


@app.post("/admin/rebuild")
def rebuild():
    with store.lock:
        cur = _current()
        new = IndexVersion(store.next_name())
        h0, m0 = cache.hits, cache.misses
        for doc_id, rec in cur.docs.items():
            new.upsert_doc(doc_id, rec["text"], cache, rec.get("source_version"))
        new.save(store.vdir(new.name), MODEL)
    _log("rebuild", built=new.name)
    return {"built": new.name, "n_docs": len(new.docs), "n_chunks": len(new.chunks), "current": cur.name,
            "hits_delta": cache.hits - h0, "misses_delta": cache.misses - m0}


@app.post("/admin/switch")
def switch(body: SwitchBody):
    with store.lock:
        old = store.current_name()
        if body.version not in store.list_versions():
            raise HTTPException(404, "version not found")
        try:
            store.set_current(body.version)
        except CorruptVersion as e:
            raise HTTPException(422, f"目标版本未通过一致性检查：{e}") from e
    _log("switch", frm=old, to=body.version)
    return {"from": old, "to": body.version}


@app.post("/admin/rollback")
def rollback():
    with store.lock:
        cur = store.current_name()
        cands = [n for n in store.list_versions() if n != cur and store.state(n) == "ready"]
        if not cands:
            raise HTTPException(400, "no version to roll back to")
        store.set_current(cands[-1])
    _log("rollback", frm=cur, to=cands[-1])
    return {"from": cur, "to": cands[-1]}
