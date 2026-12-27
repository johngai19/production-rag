"""权限过滤与缓存键。

前置过滤：在打分之前把调用者无权看到的块排除，排名只在有权限的块中产生。
后置过滤：先取前 depth 名再剔除无权限的块，结果可能不足 k 条，而且被剔除之前的候选
已经出现在检索日志、重排输入与缓存里，这些都是泄露通道。
"""

from __future__ import annotations

import hashlib

import numpy as np

LEVEL_RANK = {"dealer": 1, "internal": 2}


def allowed(doc_type: str, role: str, policy: dict, doc_id: str | None = None) -> bool:
    need = policy.get("exceptions", {}).get(doc_id) or policy["by_doc_type"][doc_type]
    return LEVEL_RANK[role] >= LEVEL_RANK[need]


def search_with_acl(scores: np.ndarray, doc_types: list[str], role: str, policy: dict, k: int = 5,
                    mode: str = "pre", depth: int = 10, doc_ids: list[str] | None = None) -> dict:
    ok = np.array([allowed(t, role, policy, None if doc_ids is None else doc_ids[i]) for i, t in enumerate(doc_types)])
    if mode == "pre":
        idx = [i for i in np.argsort(-np.where(ok, scores, -np.inf), kind="stable") if ok[i]][:k]
        return {"results": idx, "seen_unauthorized": []}
    top = list(np.argsort(-scores, kind="stable")[:depth])
    return {"results": [i for i in top if ok[i]][:k], "seen_unauthorized": [i for i in top if not ok[i]]}


def cache_key(question: str, index_version: str, role: str | None) -> str:
    """The key of a cache of answers or retrieval results must contain the permission dimension; role=None demonstrates the wrong form without it."""
    parts = [index_version, question.strip()] + ([role] if role is not None else [])
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:16]


# ---- 多租户的三层可见范围（第 16、18 章）----
# visibility 取 tenant（租户内）、role（按角色）、public（公开）三档；role 只在 visibility="role" 时生效。
# 判定所需的 user 来自服务端的会话身份，不接受客户端自报；字段缺失按最严处理（不可见）。
VISIBILITY = ("tenant", "role", "public")


def visible(doc: dict, user: dict) -> bool:
    vis = doc.get("visibility")
    if vis == "public":
        return True
    if not user.get("tenant") or doc.get("tenant") != user["tenant"]:
        return False
    if vis == "tenant":
        return True
    if vis == "role":
        return bool(doc.get("role")) and doc.get("role") == user.get("role")
    return False


def visibility_truth_table() -> list[tuple[bool, str, bool, bool]]:
    """穷举（租户相同、visibility 三档、角色匹配）十二种组合与期望结论，供单元测试与上线检查使用。"""
    rows = []
    for same_tenant in (True, False):
        for vis in VISIBILITY:
            for role_match in (True, False):
                doc = {"tenant": "A", "visibility": vis, "role": "engineer"}
                user = {"tenant": "A" if same_tenant else "B", "role": "engineer" if role_match else "sales"}
                rows.append((same_tenant, vis, role_match, visible(doc, user)))
    return rows
