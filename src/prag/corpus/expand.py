"""扩展语料：把 240 篇贯穿语料扩展到一万篇量级，用于索引、过滤与规模实验。

每篇基础文档派生 42 个变体：型号加 14 档系列后缀（无后缀与 A 至 M），版本取
V2.1、V3.0、V3.1 三档。型号、版本号、生效日期、文档编号成套替换，漏换任何
一处都会造出元数据与正文不一致的文档，过滤测试随之失真。另按固定轮转附加
区域字段（华东、华南、华北、西南），只进元数据，用来构造中等选择率的过滤条件。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Document

SUFFIXES = [""] + [chr(c) for c in range(ord("A"), ord("N"))]          # 14 values
VERSIONS = {"V2.1": "2025-03-01", "V3.0": "2026-01-15", "V3.1": "2026-09-01"}
REGIONS = ["华东", "华南", "华北", "西南"]  # East China, South China, North China, Southwest China


@dataclass
class ExpandedDoc:
    doc_id: str
    text: str
    meta: dict


def expand(docs: list[Document]) -> list[ExpandedDoc]:
    out: list[ExpandedDoc] = []
    i = 0
    for suffix in SUFFIXES:
        for version, date in VERSIONS.items():
            for d in docs:
                model = d.model + suffix
                new_id = f"{d.doc_id}-{suffix or '0'}{version.replace('.', '').replace('V', '')}"
                text = d.text.replace(d.model, model)
                text = re.sub(r"版本：V\d+\.\d+", f"版本：{version}", text)
                text = re.sub(r"生效日期：\d{4}-\d{2}-\d{2}", f"生效日期：{date}", text)
                text = text.replace(f"文档编号：{d.doc_id}", f"文档编号：{new_id}")
                meta = {"doc_id": new_id, "product": model, "version": version, "kind": d.doc_type,
                        "year": int(date[:4]), "region": REGIONS[i % len(REGIONS)], "base": d.doc_id}
                out.append(ExpandedDoc(new_id, text, meta))
                i += 1
    return out
