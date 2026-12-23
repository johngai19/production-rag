"""LanceDB 适配器：嵌入式文件型列存，适合离线评估与索引文件分发。

add 不做主键去重，同一 id 写两次会出现两行；覆盖写用 merge_insert。
过滤条件是 SQL 字符串，这里对值做转义后再拼接，避免注入。
"""

from __future__ import annotations

import numpy as np

from .base import Filter, SearchHit, VectorStore


def _lit(v) -> str:
    if isinstance(v, (int, float)):
        return str(v)
    return "'" + str(v).replace("'", "''") + "'"


def to_lance_where(flt: Filter | None) -> str | None:
    if flt is None or flt.is_empty():
        return None
    parts = [f"{k} = {_lit(v)}" for k, v in flt.equals.items()]
    parts += [f"{k} IN ({', '.join(_lit(x) for x in v)})" for k, v in flt.any_of.items()]
    parts += [f"{k} >= {_lit(v)}" for k, v in flt.gte.items()]
    return " AND ".join(parts)


class LanceStore(VectorStore):
    def __init__(self, path: str, name: str = "kb_chunks"):
        import lancedb

        self.db = lancedb.connect(path)
        self.name = name
        self.table = self.db.open_table(name) if name in self.db.table_names() else None

    def _rows(self, ids, vectors, metas):
        return [{"id": i, "vector": np.asarray(v, dtype=np.float32).tolist(), **m} for i, v, m in zip(ids, vectors, metas)]

    def add(self, ids, vectors, metas):
        rows = self._rows(ids, vectors, metas)
        if self.table is None:
            self.table = self.db.create_table(self.name, data=rows)
        else:
            self.table.add(rows)

    def upsert(self, ids, vectors, metas):
        rows = self._rows(ids, vectors, metas)
        if self.table is None:
            self.table = self.db.create_table(self.name, data=rows)
            return
        (self.table.merge_insert("id").when_matched_update_all().when_not_matched_insert_all().execute(rows))

    def build_index(self, partitions: int = 64, sub_vectors: int = 64) -> None:
        self.table.create_index(metric="cosine", num_partitions=partitions, num_sub_vectors=sub_vectors,
                                vector_column_name="vector")

    def search(self, vector, k=10, flt=None, nprobes: int | None = None, refine: int | None = None,
               prefilter: bool = True):
        q = self.table.search(np.asarray(vector, dtype=np.float32).tolist()).metric("cosine").limit(k)
        where = to_lance_where(flt)
        if where:
            q = q.where(where, prefilter=prefilter)
        if nprobes:
            q = q.nprobes(nprobes)
        if refine:
            q = q.refine_factor(refine)
        rows = q.to_list()
        return [SearchHit(r["id"], 1 - r["_distance"], {k2: v for k2, v in r.items() if k2 not in ("vector",)})
                for r in rows]

    def delete(self, ids):
        self.table.delete("id IN (" + ", ".join(_lit(i) for i in ids) + ")")

    def count(self, flt=None):
        return self.table.count_rows(to_lance_where(flt))
