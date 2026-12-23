"""Chroma 适配器：嵌入式，collection 组织，元数据为扁平的标量字典。"""

from __future__ import annotations

import numpy as np

from .base import Filter, SearchHit, VectorStore


def to_chroma_where(flt: Filter | None) -> dict | None:
    if flt is None or flt.is_empty():
        return None
    conds = [{k: v} for k, v in flt.equals.items()]
    conds += [{k: {"$in": list(v)}} for k, v in flt.any_of.items()]
    conds += [{k: {"$gte": v}} for k, v in flt.gte.items()]
    return conds[0] if len(conds) == 1 else {"$and": conds}


class ChromaStore(VectorStore):
    def __init__(self, path: str, name: str = "kb_chunks", m: int = 16, ef_construction: int = 100,
                 ef_search: int = 128, batch: int = 2000):
        import chromadb

        self.client = chromadb.PersistentClient(path=path)
        self.col = self.client.get_or_create_collection(
            name, metadata={"hnsw:space": "cosine", "hnsw:M": m,
                            "hnsw:construction_ef": ef_construction, "hnsw:search_ef": ef_search})
        self.batch = batch

    def upsert(self, ids, vectors, metas):
        for i in range(0, len(ids), self.batch):
            self.col.upsert(ids=list(ids[i:i + self.batch]),
                            embeddings=np.asarray(vectors[i:i + self.batch]).tolist(),
                            metadatas=list(metas[i:i + self.batch]))

    def add(self, ids, vectors, metas):
        """add 与 upsert 的区别：对已存在的 id，add 不报错也不覆盖。"""
        self.col.add(ids=list(ids), embeddings=np.asarray(vectors).tolist(), metadatas=list(metas))

    def search(self, vector, k=10, flt=None):
        res = self.col.query(query_embeddings=[np.asarray(vector).tolist()], n_results=k,
                             where=to_chroma_where(flt))
        return [SearchHit(i, 1 - d, m) for i, d, m in
                zip(res["ids"][0], res["distances"][0], res["metadatas"][0])]

    def delete(self, ids):
        self.col.delete(ids=list(ids))

    def count(self, flt=None):
        if flt is None or flt.is_empty():
            return self.col.count()
        return len(self.col.get(where=to_chroma_where(flt), include=[])["ids"])
