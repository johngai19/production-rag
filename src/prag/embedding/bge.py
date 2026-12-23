"""bge-m3 嵌入封装。

稠密向量 1024 维，已做 L2 归一化（内积即余弦相似度）；稀疏输出为
{词元: 权重} 字典。按「模型名 + 文本」的哈希做磁盘缓存：同一段文本
只编码一次，切分策略对照、检索对照反复使用同一批块时不重复计算。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import numpy as np

DEFAULT_MODEL = os.environ.get("PRAG_EMBED_MODEL", "BAAI/bge-m3")


class EmbeddingCache:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, dense BLOB, sparse TEXT)")

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\x00{text}".encode("utf-8")).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, tuple[np.ndarray, dict]]:
        out = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            q = f"SELECT k, dense, sparse FROM emb WHERE k IN ({','.join('?' * len(part))})"
            for k, dense, sparse in self.db.execute(q, part):
                out[k] = (np.frombuffer(dense, dtype=np.float32), json.loads(sparse))
        return out

    def put_many(self, rows: list[tuple[str, np.ndarray, dict]]) -> None:
        self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?, ?)",
                            [(k, v.astype(np.float32).tobytes(), json.dumps(s)) for k, v, s in rows])
        self.db.commit()


class BgeM3Embedder:
    """bge-m3 的稠密与稀疏编码。模型在首次调用时加载。"""

    def __init__(self, model_name: str = DEFAULT_MODEL, cache_path: str | None = "runs/emb_cache.sqlite",
                 batch_size: int = 16, max_length: int = 1024, device: str | None = None):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self.cache = EmbeddingCache(cache_path) if cache_path else None
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from FlagEmbedding import BGEM3FlagModel

            self._model = BGEM3FlagModel(self.model_name, use_fp16=False, devices=self.device)
        return self._model

    def _encode(self, texts: list[str]) -> list[tuple[np.ndarray, dict]]:
        out = self.model.encode(texts, batch_size=self.batch_size, max_length=self.max_length,
                                return_dense=True, return_sparse=True, return_colbert_vecs=False)
        dense = np.asarray(out["dense_vecs"], dtype=np.float32)
        dense /= np.linalg.norm(dense, axis=1, keepdims=True)
        sparse = [{str(k): float(v) for k, v in d.items()} for d in out["lexical_weights"]]
        return list(zip(dense, sparse))

    def encode(self, texts: list[str]) -> tuple[np.ndarray, list[dict]]:
        """返回（稠密矩阵 n×1024, 稀疏权重列表）。"""
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32), []
        keys = [EmbeddingCache.key(self.model_name, t) for t in texts]
        cached = self.cache.get_many(keys) if self.cache else {}
        todo = sorted({(k, t) for k, t in zip(keys, texts) if k not in cached})
        if todo:
            enc = self._encode([t for _, t in todo])
            new = {k: v for (k, _), v in zip(todo, enc)}
            if self.cache:
                self.cache.put_many([(k, d, s) for k, (d, s) in new.items()])
            cached.update(new)
        dense = np.stack([cached[k][0] for k in keys])
        return dense, [cached[k][1] for k in keys]

    def dense(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)[0]


def query_cache_key(query: str, model_revision: str, prefix_version: str) -> str:
    """查询向量缓存键：归一化后的查询文本 + 模型检查点版本 + 前缀配置版本，三者缺一不可。"""
    import re
    import unicodedata

    norm = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", query)).strip()
    return hashlib.sha256(f"{model_revision}\x00{prefix_version}\x00{norm}".encode("utf-8")).hexdigest()
