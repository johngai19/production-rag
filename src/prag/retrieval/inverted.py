"""倒排索引与 BM25 的三个变体。

rank-bm25 对每条查询逐篇计算全库文档的分数；倒排索引只访问含有查询词项的文档。
本模块用同一份倒排表实现 Lucene 形式的 BM25、BM25+ 与 BM25F，并提供按分数上界裁剪的
top-k 检索（MaxScore），用于观察裁剪跳过了多少次打分。
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from .tokenize import tokenize


@dataclass
class SearchStats:
    postings_scored: int = 0     # 实际打分的倒排条目数
    postings_total: int = 0      # 查询词项的倒排条目总数


@dataclass
class InvertedIndex:
    """fields 的每个元素是一篇文档：字段名 -> 文本。单字段文档写成 {"body": 文本}。"""

    tokenizer: Callable[[str], list[str]] = tokenize
    k1: float = 1.5
    b: float = 0.75
    delta: float = 0.0                                   # 大于 0 时为 BM25+
    boosts: Mapping[str, float] = field(default_factory=lambda: {"body": 1.0})

    def build(self, docs: Sequence[Mapping[str, str]]) -> "InvertedIndex":
        self.n = len(docs)
        tfs = [{f: Counter(self.tokenizer(d.get(f, ""))) for f in self.boosts} for d in docs]
        lens = [{f: sum(c.values()) for f, c in t.items()} for t in tfs]
        self.avg = {f: (sum(x[f] for x in lens) / self.n) or 1.0 for f in self.boosts}
        self.postings: dict[str, dict[int, float]] = defaultdict(dict)
        for i, (t, ln) in enumerate(zip(tfs, lens)):
            for f, w in self.boosts.items():
                norm = 1 - self.b + self.b * ln[f] / self.avg[f]
                for term, tf in t[f].items():
                    # 各字段分别做长度归一，按权重相加之后再进入饱和函数（BM25F）
                    self.postings[term][i] = self.postings[term].get(i, 0.0) + w * tf / norm
        self.upper = {t: max(self._sat(x) for x in p.values()) * self.idf(t) for t, p in self.postings.items()}
        return self

    def idf(self, term: str) -> float:
        n = len(self.postings.get(term, ()))
        return math.log(1 + (self.n - n + 0.5) / (n + 0.5))

    def _sat(self, tf: float) -> float:
        return tf * (self.k1 + 1) / (tf + self.k1) + self.delta

    def scores(self, query: str) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for term in self.tokenizer(query):
            idf = self.idf(term)
            for doc, tf in self.postings.get(term, {}).items():
                out[doc] += idf * self._sat(tf)
        return dict(out)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        return sorted(s.items(), key=lambda x: (-x[1], x[0]))[:k]

    def search_maxscore(self, query: str, k: int = 10) -> tuple[list[tuple[int, float]], SearchStats]:
        """按词项上界从大到小处理；剩余词项的上界之和不超过第 k 名的分数时，不再接纳新文档。"""
        weight = Counter(self.tokenizer(query))
        terms = sorted((t for t in weight if t in self.postings), key=lambda t: -weight[t] * self.upper[t])
        rest = [0.0] * (len(terms) + 1)
        for i in range(len(terms) - 1, -1, -1):
            rest[i] = rest[i + 1] + weight[terms[i]] * self.upper[terms[i]]
        acc: dict[int, float] = {}
        st = SearchStats(postings_total=sum(len(self.postings[t]) for t in terms))
        for i, t in enumerate(terms):
            kth = heapq.nlargest(k, acc.values())[-1] if len(acc) >= k else -1.0
            admit = rest[i] >= kth                       # 新文档还有没有可能进入前 k
            if admit:
                targets = self.postings[t].keys()
            else:
                acc = {d: s for d, s in acc.items() if s + rest[i] >= kth}
                targets = acc.keys() & self.postings[t].keys()
            w = weight[t] * self.idf(t)
            for d in list(targets):
                acc[d] = acc.get(d, 0.0) + w * self._sat(self.postings[t][d])
                st.postings_scored += 1
        return sorted(acc.items(), key=lambda x: (-x[1], x[0]))[:k], st
