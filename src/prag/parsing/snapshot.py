"""语料快照：清单、快照编号与两次快照之间的差异。"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ManifestRow:
    doc_id: str
    version: str
    effective: str
    body_hash: str        # 正文（去掉文首元数据行与空白）的摘要
    meta_hash: str        # 编号以外的元数据摘要


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def manifest(docs: Iterable) -> dict[str, ManifestRow]:
    out = {}
    for d in docs:
        body = re.sub(r"\s+", "", "".join(t for _, t in d.sections))
        out[d.doc_id] = ManifestRow(d.doc_id, d.version, d.effective, _h(body), _h(f"{d.title}|{d.version}|{d.effective}"))
    return out


def snapshot_id(m: dict[str, ManifestRow]) -> str:
    return _h("\n".join(f"{r.doc_id}|{r.body_hash}|{r.meta_hash}" for r in sorted(m.values(), key=lambda r: r.doc_id)))


def diff(old: dict[str, ManifestRow], new: dict[str, ManifestRow]) -> dict[str, list[str]]:
    """正文变化与仅元数据变化分开：前者需要重新嵌入，后者只需更新载荷。"""
    both = old.keys() & new.keys()
    return {"added": sorted(new.keys() - old.keys()), "removed": sorted(old.keys() - new.keys()),
            "body_changed": sorted(k for k in both if old[k].body_hash != new[k].body_hash),
            "meta_only": sorted(k for k in both if old[k].body_hash == new[k].body_hash and old[k].meta_hash != new[k].meta_hash)}
