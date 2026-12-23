"""pgvector 适配器：向量与业务数据同在 PostgreSQL，过滤就是 SQL 的 WHERE。

写入用 INSERT ... ON CONFLICT DO UPDATE 实现覆盖；普通 INSERT 遇到重复主键会报唯一约束错误。
过滤条件一律参数化，不拼接字符串。
"""

from __future__ import annotations

import json

import numpy as np

from .base import Filter, SearchHit, VectorStore


def to_sql_where(flt: Filter | None) -> tuple[str, list]:
    if flt is None or flt.is_empty():
        return "", []
    clauses, params = [], []
    for k, v in flt.equals.items():
        clauses.append("meta->>%s = %s"); params += [k, str(v)]
    for k, v in flt.any_of.items():
        clauses.append("meta->>%s = ANY(%s)"); params += [k, [str(x) for x in v]]
    for k, v in flt.gte.items():
        clauses.append("(meta->>%s)::numeric >= %s"); params += [k, v]
    return "WHERE " + " AND ".join(clauses), params


class PgVectorStore(VectorStore):
    def __init__(self, dsn: str, table: str, dim: int, m: int = 16, ef_construction: int = 100,
                 ef_search: int = 64, recreate: bool = False):
        import psycopg
        from pgvector.psycopg import register_vector

        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.table, self.dim, self.ef_search = table, dim, ef_search
        self.m, self.efc = m, ef_construction
        if recreate:
            self.conn.execute(f"DROP TABLE IF EXISTS {table}")
        self.conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (id text PRIMARY KEY, embedding vector({dim}), meta jsonb)")

    def build_index(self) -> None:
        self.conn.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} "
                          f"USING hnsw (embedding vector_cosine_ops) WITH (m = {self.m}, ef_construction = {self.efc})")
        self.conn.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_product ON {self.table} ((meta->>'product'))")
        self.conn.execute(f"ANALYZE {self.table}")

    def insert(self, ids, vectors, metas):
        """普通插入：主键重复时抛出唯一约束错误。"""
        with self.conn.cursor() as cur:
            cur.executemany(f"INSERT INTO {self.table} (id, embedding, meta) VALUES (%s, %s, %s)",
                            [(i, np.asarray(v, dtype=np.float32), json.dumps(m, ensure_ascii=False))
                             for i, v, m in zip(ids, vectors, metas)])

    def upsert(self, ids, vectors, metas):
        with self.conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (id, embedding, meta) VALUES (%s, %s, %s) "
                f"ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding, meta = EXCLUDED.meta",
                [(i, np.asarray(v, dtype=np.float32), json.dumps(m, ensure_ascii=False))
                 for i, v, m in zip(ids, vectors, metas)])

    def search(self, vector, k=10, flt=None, iterative: bool = False):
        where, params = to_sql_where(flt)
        with self.conn.transaction():
            self.conn.execute(f"SET LOCAL hnsw.ef_search = {int(self.ef_search)}")
            self.conn.execute(f"SET LOCAL hnsw.iterative_scan = {'relaxed_order' if iterative else 'off'}")
            rows = self.conn.execute(
                f"SELECT id, 1 - (embedding <=> %s) AS score, meta FROM {self.table} {where} "
                f"ORDER BY embedding <=> %s LIMIT %s",
                [np.asarray(vector, dtype=np.float32), *params, np.asarray(vector, dtype=np.float32), k]).fetchall()
        return [SearchHit(r[0], float(r[1]), r[2]) for r in rows]

    def delete(self, ids):
        self.conn.execute(f"DELETE FROM {self.table} WHERE id = ANY(%s)", [list(ids)])

    def count(self, flt=None):
        where, params = to_sql_where(flt)
        return self.conn.execute(f"SELECT count(*) FROM {self.table} {where}", params).fetchone()[0]
