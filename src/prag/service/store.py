"""文件型索引存储：版本目录、版本指针、嵌入缓存。

目录布局：
    <root>/current.txt               现行版本名（版本指针）
    <root>/embedding_cache.json      嵌入缓存，键为「模型名 + 文本」的 SHA-256，全部版本共用
    <root>/versions/vN/docs.json     文档原文、内容哈希、块数、已处理的源头版本号
    <root>/versions/vN/chunks.json   块文本与所属文档，与 vectors.npy 同序
    <root>/versions/vN/vectors.npy   块向量（已归一化）
    <root>/versions/vN/meta.json     出生记录：模型名、切分方式、规范化版本、文档数、块数、构建时间

每个文件都先写临时文件再原子改名；版本加载时做一致性断言，不通过就拒绝服务该版本。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..chunking.splitters import split_sections

NORMALIZE_VERSION = "norm-v1"
CHUNKING = "section+title"


class CorruptVersion(Exception):
    """版本目录不完整或块与向量对不上。"""


def normalize(text: str) -> str:
    """哈希与切分之前的文本规范化：统一行尾、NFC、去掉行尾空白、折叠多余空行。
    规则属于索引期配置，修改就要走版本流程（NORMALIZE_VERSION 随之递增）。"""
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def chunk_text(doc_id: str, text: str) -> list[dict]:
    """按二级标题切分；文首并入第一节；嵌入文本为「文档标题｜节标题｜节正文」。"""
    text = normalize(text)
    m = re.match(r"#\s*(.+)", text)
    title = m.group(1).strip() if m else doc_id
    secs = split_sections(text)
    if len(secs) > 1 and secs[0][1] == "文首":
        (a, _), _ = secs[0]
        (_, b), name = secs[1]
        secs = [((a, b), name)] + secs[2:]
    out = []
    for i, ((a, b), name) in enumerate(secs):
        body = text[a:b].strip()
        if body:
            out.append({"doc_id": doc_id, "seq": i, "section": name, "text": body,
                        "embed": f"{title}｜{name}｜{body}"})
    return out


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class EmbeddingCache:
    """文本到向量的缓存。加载失败时降级为空缓存：缓存层的故障不能变成服务故障。"""

    def __init__(self, path: Path, model_name: str, encode: Callable[[list[str]], np.ndarray]):
        self.path, self.model_name, self.encode_fn = path, model_name, encode
        self.hits = self.misses = 0
        self.load_error: str | None = None
        try:
            self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            self.data, self.load_error = {}, f"{type(e).__name__}"

    def key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}\n{text}".encode("utf-8")).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [self.key(t) for t in texts]
        todo = [i for i, k in enumerate(keys) if k not in self.data]
        self.misses += len(todo)
        self.hits += len(texts) - len(todo)
        if todo:
            vecs = self.encode_fn([texts[i] for i in todo])
            for i, v in zip(todo, vecs):
                self.data[keys[i]] = [round(float(x), 6) for x in v]
            _atomic_write(self.path, json.dumps(self.data).encode("utf-8"))
        return np.array([self.data[k] for k in keys], dtype=np.float32)


@dataclass
class IndexVersion:
    name: str
    docs: dict = field(default_factory=dict)
    chunks: list = field(default_factory=list)
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, vdir: Path) -> "IndexVersion":
        try:
            meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
            docs = json.loads((vdir / "docs.json").read_text(encoding="utf-8"))
            chunks = json.loads((vdir / "chunks.json").read_text(encoding="utf-8"))
            vectors = np.load(vdir / "vectors.npy")
        except (FileNotFoundError, json.JSONDecodeError, ValueError, OSError) as e:
            raise CorruptVersion(f"{vdir.name}: 文件缺失或无法解析（{type(e).__name__}）") from e
        for name, digest in meta.get("files", {}).items():          # 出生记录里登记的文件哈希
            if hashlib.sha256((vdir / name).read_bytes()).hexdigest() != digest:
                raise CorruptVersion(f"{vdir.name}: {name} 与出生记录中的哈希不符")
        v = cls(vdir.name, docs, chunks, vectors, meta)
        v.check()
        return v

    def check(self) -> None:
        """Consistency assertions: chunk count equals the number of vector rows; the chunk count recorded for each document equals the actual one; counts agree with the birth record."""
        n_vec = self.vectors.shape[0] if self.vectors.ndim == 2 else 0
        if len(self.chunks) != n_vec:
            raise CorruptVersion(f"{self.name}: chunk count {len(self.chunks)} differs from vector rows {n_vec}")
        per_doc: dict[str, int] = {}
        for c in self.chunks:
            per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
        for d, rec in self.docs.items():
            if per_doc.get(d, 0) != rec["n_chunks"]:
                raise CorruptVersion(f"{self.name}: {d} records {rec['n_chunks']} chunks, actual {per_doc.get(d, 0)}")
        if self.meta and (self.meta.get("n_docs") != len(self.docs) or self.meta.get("n_chunks") != len(self.chunks)):
            raise CorruptVersion(f"{self.name}: counts do not match meta.json")

    def save(self, vdir: Path, model_name: str) -> None:
        vdir.mkdir(parents=True, exist_ok=True)
        built_at = self.meta.get("built_at") or time.strftime("%Y-%m-%dT%H:%M:%S")
        files = {"docs.json": json.dumps(self.docs, ensure_ascii=False).encode("utf-8"),
                 "chunks.json": json.dumps(self.chunks, ensure_ascii=False).encode("utf-8")}
        for name, data in files.items():
            _atomic_write(vdir / name, data)
        tmp = vdir / "vectors.tmp.npy"
        np.save(tmp, self.vectors)
        os.replace(tmp, vdir / "vectors.npy")
        files["vectors.npy"] = (vdir / "vectors.npy").read_bytes()
        self.meta = {"model": model_name, "chunking": CHUNKING, "normalize": NORMALIZE_VERSION,
                     "n_docs": len(self.docs), "n_chunks": len(self.chunks), "built_at": built_at,
                     "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}
        # 出生记录最后写：其中登记了另外三个文件的哈希，写到一半退出时新旧文件混杂，加载即可发现
        _atomic_write(vdir / "meta.json", json.dumps(self.meta, ensure_ascii=False).encode("utf-8"))

    def upsert_doc(self, doc_id: str, text: str, cache: EmbeddingCache, source_version: int | None = None) -> dict:
        """Change if present, create if absent. Same content hash: return at once. A source version no greater than the one already processed is dropped (an old event out of order).
        Vectors are computed first and the state is changed afterward: if embedding fails, the index stays as it was."""
        old = self.docs.get(doc_id)
        if old and source_version is not None and old.get("source_version") is not None \
                and source_version <= old["source_version"]:
            return {"changed": False, "stale": True, "n_chunks": old["n_chunks"]}
        h = content_hash(text)
        if old and old["hash"] == h:
            if source_version is not None:
                old["source_version"] = source_version
            return {"changed": False, "stale": False, "n_chunks": old["n_chunks"]}
        new_chunks = chunk_text(doc_id, text)
        new_vecs = cache.embed([c["embed"] for c in new_chunks])          # compute vectors first
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        dim = new_vecs.shape[1] if len(new_vecs) else (self.vectors.shape[1] if self.vectors.size else 0)
        kept = self.vectors[keep] if self.vectors.size else np.zeros((0, dim), dtype=np.float32)
        self.chunks = [self.chunks[i] for i in keep] + new_chunks          # chunks and vectors are regrouped with the same indexes
        self.vectors = np.vstack([kept, new_vecs]) if len(kept) else new_vecs
        self.docs[doc_id] = {"text": normalize(text), "hash": h, "n_chunks": len(new_chunks),
                             "source_version": source_version}
        return {"changed": True, "stale": False, "n_chunks": len(new_chunks)}

    def delete_doc(self, doc_id: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep]
        self.docs.pop(doc_id, None)

    def search(self, qvec: np.ndarray, k: int = 5) -> list[dict]:
        """文档级返回：k 是文档数；同一文档只保留最高分的块。"""
        if not self.chunks:
            return []
        scores = self.vectors @ qvec
        out, seen = [], set()
        for i in np.argsort(-scores, kind="stable"):
            c = self.chunks[i]
            if c["doc_id"] in seen:
                continue
            seen.add(c["doc_id"])
            out.append({"doc_id": c["doc_id"], "score": round(float(scores[i]), 4), "section": c["section"],
                        "text": c["text"][:200]})
            if len(out) == k:
                break
        return out


class VersionStore:
    """版本目录与指针。写操作由调用方持锁串行化。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        (self.root / "versions").mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def vdir(self, name: str) -> Path:
        return self.root / "versions" / name

    def list_versions(self) -> list[str]:
        names = [p.name for p in (self.root / "versions").iterdir() if p.is_dir() and re.fullmatch(r"v\d+", p.name)]
        return sorted(names, key=lambda n: int(n[1:]))

    def current_name(self) -> str | None:
        p = self.root / "current.txt"
        if not p.exists():
            return None
        name = p.read_text(encoding="utf-8").strip()
        return name if re.fullmatch(r"v\d+", name) else ""

    def set_current(self, name: str) -> None:
        IndexVersion.load(self.vdir(name))          # 只允许切到通过一致性断言的版本
        _atomic_write(self.root / "current.txt", name.encode("utf-8"))

    def next_name(self) -> str:
        vs = self.list_versions()
        return f"v{int(vs[-1][1:]) + 1}" if vs else "v1"

    def state(self, name: str) -> str:
        """构建中（出生记录未落盘或断言不过）、就绪、现行。"""
        if name == self.current_name():
            return "current"
        try:
            IndexVersion.load(self.vdir(name))
            return "ready"
        except CorruptVersion:
            return "building_or_corrupt"
