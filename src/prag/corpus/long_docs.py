"""长文档语料：把同一型号同一版本的 6 节手册拼成一篇完整手册。

贯穿语料按节拆分，每篇只有三百多字，多数切分策略在它上面根本不发生切分。
长文档语料用来观察块大小与重叠在真正需要切分的文档上的差异。拼接时保留
每节的二级标题，并记录每节在长文档中的字符区间，用来判定金标块。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .loader import Document, parse_document


@dataclass
class LongDoc:
    doc: Document
    section_spans: dict[str, tuple[int, int]]   # 原节文档编号 -> 在长文档中的区间


def build_long_manuals(docs: list[Document]) -> list[LongDoc]:
    groups: dict[tuple[str, str], list[Document]] = defaultdict(list)
    for d in docs:
        if d.doc_type == "manual":
            groups[(d.model, d.version)].append(d)
    out = []
    for (model, version), parts in sorted(groups.items()):
        parts.sort(key=lambda d: d.doc_id)
        first = parts[0]
        line = first.product_line
        doc_id = f"MANUAL-{model}-{version}"
        head = (f"# {model} {line}维护手册（完整版）\n\n"
                f"文档编号：{doc_id}　版本：{version}　生效日期：{first.effective}　发布单位：{first.publisher}\n")
        body, spans = head, {}
        for p in parts:
            sec_title = p.title.split("维护手册 ")[1]          # 第1节 润滑油更换
            block = f"\n## {sec_title}\n\n" + "\n\n".join(t for _, t in p.sections) + "\n"
            spans[p.doc_id] = (len(body), len(body) + len(block))
            body += block
        long_doc = parse_document(body, path=None)
        long_doc.doc_id = doc_id
        out.append(LongDoc(long_doc, spans))
    return out
