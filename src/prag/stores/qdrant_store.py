"""Qdrant 适配器：服务模式，point = 向量 + payload，payload 字段建索引后参与过滤。

Qdrant 只有 upsert 语义；点的 id 必须是无符号整数或 UUID，业务编号放进 payload，
id 由业务编号确定性地生成 UUID，保证同一编号重复写入时覆盖同一个点。
"""

from __future__ import annotations

import uuid

import numpy as np

from .base import Filter, SearchHit, VectorStore


def point_id(doc_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id))


def to_qdrant_filter(flt: Filter | None):
    from qdrant_client import models as qm

    if flt is None or flt.is_empty():
        return None
    must = [qm.FieldCondition(key=k, match=qm.MatchValue(value=v)) for k, v in flt.equals.items()]
    must += [qm.FieldCondition(key=k, match=qm.MatchAny(any=list(v))) for k, v in flt.any_of.items()]
    must += [qm.FieldCondition(key=k, range=qm.Range(gte=v)) for k, v in flt.gte.items()]
    return qm.Filter(must=must)


class QdrantStore(VectorStore):
    def __init__(self, url: str, name: str, dim: int, m: int = 16, ef_construct: int = 100,
                 ef: int = 128, keyword_fields=(), integer_fields=(), recreate: bool = False):
        from qdrant_client import QdrantClient, models as qm

        self.qm = qm
        self.client = QdrantClient(url=url, timeout=120)
        self.name, self.ef = name, ef
        if recreate and self.client.collection_exists(name):
            self.client.delete_collection(name)
        if not self.client.collection_exists(name):
            self.client.create_collection(
                name, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
                hnsw_config=qm.HnswConfigDiff(m=m, ef_construct=ef_construct))
            for f in keyword_fields:
                self.client.create_payload_index(name, f, field_schema=qm.PayloadSchemaType.KEYWORD)
            for f in integer_fields:
                self.client.create_payload_index(name, f, field_schema=qm.PayloadSchemaType.INTEGER)

    def upsert(self, ids, vectors, metas, batch: int = 1000):
        for i in range(0, len(ids), batch):
            pts = [self.qm.PointStruct(id=point_id(d), vector=np.asarray(v).tolist(), payload={**m, "doc_id": d})
                   for d, v, m in zip(ids[i:i + batch], vectors[i:i + batch], metas[i:i + batch])]
            self.client.upsert(self.name, points=pts, wait=True)

    def search(self, vector, k=10, flt=None):
        res = self.client.query_points(self.name, query=np.asarray(vector).tolist(), limit=k,
                                       query_filter=to_qdrant_filter(flt),
                                       search_params=self.qm.SearchParams(hnsw_ef=self.ef), with_payload=True)
        return [SearchHit(p.payload["doc_id"], p.score, p.payload) for p in res.points]

    def delete(self, ids):
        self.client.delete(self.name, points_selector=self.qm.PointIdsList(points=[point_id(i) for i in ids]))

    def count(self, flt=None):
        return self.client.count(self.name, count_filter=to_qdrant_filter(flt), exact=True).count
