"""交叉编码器重排。

交叉编码器把查询与候选拼在一起输入模型，直接输出相关度分数。它没有可以预先计算的
文档表示，候选数就是推理次数，只能用在第二阶段。接口约定三件事：返回全部候选的
完整次序（截断留给消费者）；带回第一阶段的名次与分数；保留重排分数的原始形态。
重排失败或超时时，按第一阶段的次序返回，并标记降级。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


@dataclass
class RerankResult:
    order: list[str]                         # candidate IDs after reranking
    scores: dict[str, float]                 # reranking scores (raw)
    first_stage_rank: dict[str, int]         # first-stage rank (from 1)
    degraded: bool = False
    latency: float = 0.0
    notes: list[str] = field(default_factory=list)


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", max_length: int = 512,
                 batch_size: int = 16, cache_path: str | None = "runs/rerank_cache.sqlite",
                 timeout: float | None = None):
        self.model_name, self.max_length, self.batch_size, self.timeout = model_name, max_length, batch_size, timeout
        self._model = None
        self.db = None
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(cache_path)
            self.db.execute("CREATE TABLE IF NOT EXISTS s (k TEXT PRIMARY KEY, v REAL)")

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=self.max_length, device="cpu")
        return self._model

    def _key(self, q: str, t: str) -> str:
        return hashlib.sha256(f"{self.model_name}\x00{q}\x00{t}".encode()).hexdigest()

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        keys = [self._key(query, t) for t in texts]
        got = {}
        if self.db:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                got.update(dict(self.db.execute(f"SELECT k, v FROM s WHERE k IN ({','.join('?' * len(part))})", part)))
        todo = [(k, t) for k, t in zip(keys, texts) if k not in got]
        if todo:
            # 按长度排序组批，减少填充浪费；结果按原下标映射回去
            todo.sort(key=lambda kt: len(kt[1]))
            vals = self.model.predict([(query, t) for _, t in todo], batch_size=self.batch_size,
                                      show_progress_bar=False)
            new = {k: float(v) for (k, _), v in zip(todo, vals)}
            got.update(new)
            if self.db:
                self.db.executemany("INSERT OR REPLACE INTO s VALUES (?, ?)", list(new.items()))
                self.db.commit()
        return [got[k] for k in keys]

    def rerank(self, query: str, candidates: Sequence[tuple[str, str]]) -> RerankResult:
        """candidates are (ID, text) pairs in first-stage order."""
        first = {cid: i + 1 for i, (cid, _) in enumerate(candidates)}
        t = time.perf_counter()
        try:
            scores = self.score(query, [txt for _, txt in candidates])
        except Exception as err:  # noqa: BLE001  (degrade to first-stage order when reranking fails)
            return RerankResult([c for c, _ in candidates], {}, first, degraded=True,
                                notes=[f"reranking failed: {type(err).__name__}"])
        latency = time.perf_counter() - t
        if self.timeout is not None and latency > self.timeout:
            return RerankResult([c for c, _ in candidates], {}, first, degraded=True, latency=latency,
                                notes=["reranking timed out"])
        sc = {cid: s for (cid, _), s in zip(candidates, scores)}
        order = sorted(sc, key=lambda c: (-sc[c], first[c]))
        return RerankResult(order, sc, first, latency=latency)


def blend(first_scores: dict[str, float], rerank_scores: dict[str, float], w: float) -> list[str]:
    """Score blending: min-max normalize each group of scores and add them by weight; w is the weight on the reranking side."""
    from ..retrieval.fusion import minmax, ranked

    a, b = minmax(first_scores), minmax(rerank_scores)
    return ranked({d: (1 - w) * a.get(d, 0.0) + w * b.get(d, 0.0) for d in set(a) | set(b)})
