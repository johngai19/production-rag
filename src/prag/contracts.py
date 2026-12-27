"""环节边界上的接口约定：每个函数检查一个环节的产物，违反时抛出 ContractError。"""

from __future__ import annotations

import re
from typing import Mapping, Sequence

_CITE = re.compile(r"\[E(\d+)\]")


class ContractError(ValueError):
    pass


def check_index(source_chunk_ids: set[str], indexed_ids: set[str], dim: int, expected_dim: int) -> None:
    """索引与源块一一对应，向量维度与模型一致。"""
    if dim != expected_dim:
        raise ContractError(f"向量维度 {dim} 与模型维度 {expected_dim} 不符")
    missing, orphan = source_chunk_ids - indexed_ids, indexed_ids - source_chunk_ids
    if missing or orphan:
        raise ContractError(f"索引与源块不一致：缺 {len(missing)} 块，多 {len(orphan)} 块")


def check_candidates(cands: Sequence[Mapping], flt: Mapping[str, str]) -> None:
    """过滤条件必须在每个候选上成立；候选按分数降序，编号不重复。"""
    for c in cands:
        bad = {k: c.get(k) for k, v in flt.items() if c.get(k) != v}
        if bad:
            raise ContractError(f"候选 {c['doc_id']} 不满足过滤条件：{bad}")
    scores = [c["score"] for c in cands]
    if scores != sorted(scores, reverse=True):
        raise ContractError("候选未按分数降序排列")
    if len({c["doc_id"] for c in cands}) != len(cands):
        raise ContractError("候选中有重复编号")


def check_context(blocks: Sequence[Mapping], required: Sequence[str] = ("doc_id", "title", "version")) -> None:
    """每个证据块都带来源字段；同一文档族出现两个版本时必须标明替代关系。"""
    for b in blocks:
        lost = [f for f in required if not b.get(f)]
        if lost:
            raise ContractError(f"证据块 {b.get('doc_id') or '（无编号）'} 缺少来源字段：{lost}")
    versions: dict[str, set[str]] = {}
    for b in blocks:
        versions.setdefault(b.get("family", b["doc_id"]), set()).add(b["version"])
    for fam, vs in versions.items():
        if len(vs) > 1 and not any(b.get("superseded_by") for b in blocks if b.get("family") == fam):
            raise ContractError(f"文档族 {fam} 同时出现 {sorted(vs)}，没有替代关系")


def check_answer(answer: str, n_evidence: int) -> None:
    """引用编号必须存在；没有引用的答案不放行（拒答除外）。"""
    ids = [int(x) for x in _CITE.findall(answer)]
    ghost = [i for i in ids if not 1 <= i <= n_evidence]
    if ghost:
        raise ContractError(f"引用了不存在的证据编号：{ghost}")
    if not ids and "证据不足" not in answer:
        raise ContractError("答案没有引用，也不是拒答")
