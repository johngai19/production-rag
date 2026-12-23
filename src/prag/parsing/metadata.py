"""文档元数据规范：十个字段、四组，以及入库时的一致性断言。

标识组：doc_id、title、kind
归属组：product、source
版本组：version、effective_date、supersedes、content_hash
权限组：access
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from ..corpus.loader import Document

FIELDS = ["doc_id", "title", "kind", "product", "source", "version",
          "effective_date", "supersedes", "content_hash", "access"]


@dataclass
class DocMeta:
    doc_id: str
    title: str
    kind: str
    product: str
    source: str
    version: str
    effective_date: str
    supersedes: str | None
    content_hash: str
    access: str

    def to_dict(self) -> dict:
        return asdict(self)


def content_hash(body: str) -> str:
    """正文的 SHA-256。先去掉全部空白，排版差异不触发变更。"""
    return hashlib.sha256(re.sub(r"\s+", "", body).encode("utf-8")).hexdigest()


def load_access_policy(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def build_meta(doc: Document, policy: dict, source_root: str = "data/corpus") -> DocMeta:
    access = policy.get("exceptions", {}).get(doc.doc_id) or policy["by_doc_type"][doc.doc_type]
    return DocMeta(
        doc_id=doc.doc_id, title=doc.title, kind=doc.doc_type, product=doc.model,
        source=f"{source_root}/{doc.doc_type}/{doc.doc_id}.md", version=doc.version,
        effective_date=doc.effective, supersedes=doc.supersedes,
        content_hash=content_hash(doc.body), access=access,
    )


class MetadataError(ValueError):
    """元数据断言失败。失败的文档进入人工队列，不进入切分。"""


def check_meta(meta: DocMeta, catalog: dict[str, DocMeta], file_stem: str,
               header_version: str, ingest_date: dt.date, policy: dict) -> list[str]:
    """五条一致性断言，返回违反项列表（空列表表示通过）。

    1. doc_id 与文件名一致；
    2. version 与文首版本行一致；
    3. effective_date 不晚于入库日期；
    4. supersedes 指向的文档存在，且型号、类型相同；
    5. 同一 doc_id 已有记录时，content_hash 不同须告警（不静默覆盖）。
    另检查必填字段非空、access 取值合法。
    """
    errs = []
    for f in FIELDS:
        if f != "supersedes" and not getattr(meta, f):
            errs.append(f"必填字段为空：{f}")
    if meta.access not in policy["levels"]:
        errs.append(f"access 取值非法：{meta.access}")
    if meta.doc_id != file_stem:
        errs.append(f"doc_id {meta.doc_id} 与文件名 {file_stem} 不一致")
    if meta.version != header_version:
        errs.append(f"version {meta.version} 与文首版本行 {header_version} 不一致")
    if dt.date.fromisoformat(meta.effective_date) > ingest_date:
        errs.append(f"effective_date {meta.effective_date} 晚于入库日期 {ingest_date}")
    if meta.supersedes:
        prev = catalog.get(meta.supersedes)
        if prev is None:
            errs.append(f"supersedes 指向不存在的文档 {meta.supersedes}")
        elif (prev.product, prev.kind) != (meta.product, meta.kind):
            errs.append(f"supersedes 指向的 {prev.doc_id} 型号或类型不同")
    old = catalog.get(meta.doc_id)
    if old is not None and old.content_hash != meta.content_hash:
        errs.append(f"{meta.doc_id} 已有正文不同的记录，需走变更流程")
    return errs
