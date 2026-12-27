"""块记录与按策略切分文档。

每个块带三类附加信息：继承自文档的元数据（过滤用）、位置信息（块序号、
所属节、字符偏移，引用与组装去重用）、血缘信息（切分策略与内容哈希，
增量更新用）。embed_text 是送进嵌入模型与索引的文本，可以在块文本前
拼接文档标题与节标题；text 是展示与组装时使用的原文，两者分开存放。
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Callable

from ..corpus.loader import Document
from .splitters import split_fixed, split_recursive, split_sections, split_semantic, split_whole


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    embed_text: str
    char_start: int
    char_end: int
    section: str = ""
    strategy: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["content_hash"] = self.content_hash
        return d


def _section_of(doc: Document, pos: int) -> str:
    title = "文首"
    for (start, _), name in split_sections(doc.text):
        if start <= pos:
            title = name
    return title


def chunk_document(doc: Document, strategy: str, *, size: int = 400, overlap: int = 0,
                   title_prefix: bool = False, merge_head: bool = False, embed: Callable | None = None,
                   threshold: float = 0.5, max_size: int = 800) -> list[Chunk]:
    """按策略切分一篇文档。strategy 取 whole、fixed、recursive、section、semantic。

    title_prefix=True 时，embed_text = 「文档标题｜节标题｜块文本」，只影响嵌入与索引。
    merge_head=True 时（仅 section 策略），文首（一级标题与元数据行）并入第一节，
    不单独成块：单独成块的文首只有标题与元数据，没有任何事实，却与标题词相关的
    问题高度相似，会挤占含答案的节块。
    """
    text = doc.text
    if strategy == "whole":
        spans = [(s, "") for s in split_whole(text)]
    elif strategy == "fixed":
        spans = [(s, "") for s in split_fixed(text, size, overlap)]
    elif strategy == "recursive":
        spans = [(s, "") for s in split_recursive(text, size)]
    elif strategy == "section":
        spans = split_sections(text)
        if merge_head and len(spans) > 1 and spans[0][1] == "文首":
            (a, _), _ = spans[0]
            (_, b), name = spans[1]
            spans = [((a, b), name)] + spans[2:]
    elif strategy == "semantic":
        if embed is None:
            raise ValueError("语义切分需要传入 embed 函数")
        spans = [(s, "") for s in split_semantic(text, embed, threshold, max_size)]
    else:
        raise ValueError(f"未知切分策略：{strategy}")
    chunks = []
    meta = doc.metadata()
    for i, ((a, b), sec) in enumerate(spans):
        body = text[a:b]
        sec = sec or _section_of(doc, a)
        embed_text = f"{doc.title}｜{sec}｜{body.strip()}" if title_prefix else body.strip()
        chunks.append(Chunk(chunk_id=f"{doc.doc_id}#{i}", doc_id=doc.doc_id, text=body,
                            embed_text=embed_text, char_start=a, char_end=b, section=sec,
                            strategy=strategy, meta=meta))
    return chunks


STRATEGIES: dict[str, dict] = {
    "whole": {"strategy": "whole"},
    "fixed100": {"strategy": "fixed", "size": 100},
    "fixed200": {"strategy": "fixed", "size": 200},
    "fixed400": {"strategy": "fixed", "size": 400},
    "fixed200_o40": {"strategy": "fixed", "size": 200, "overlap": 40},
    "fixed400_o80": {"strategy": "fixed", "size": 400, "overlap": 80},
    "recursive200": {"strategy": "recursive", "size": 200},
    "section": {"strategy": "section"},
    "section_title": {"strategy": "section", "title_prefix": True},
    "section_title_merged": {"strategy": "section", "title_prefix": True, "merge_head": True},
}


def merge_spans(chunks):
    """Merge selected chunks by document and offset; returns [(doc_id, start, end, [chunk_id, ...]), ...].

    Overlapping or adjoining chunks become one evidence segment, and the mapping from segment to original chunks is kept so that citations can be traced back.
    """
    merged = []
    for c in sorted(chunks, key=lambda c: (c.doc_id, c.char_start)):
        if merged and merged[-1][0] == c.doc_id and c.char_start <= merged[-1][2]:
            doc_id, start, end, ids = merged[-1]
            merged[-1] = (doc_id, start, max(end, c.char_end), ids + [c.chunk_id])
        else:
            merged.append((c.doc_id, c.char_start, c.char_end, [c.chunk_id]))
    return merged
