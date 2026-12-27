"""由配置差异推出需要重跑的评估项。"""

from __future__ import annotations

from .config import CaseConfig, change_scope

IMPACT = {
    "chunking": {"重建索引", "块级金标重算", "检索全集", "组装扫描", "生成全集"},
    "embed_model": {"重建索引", "检索全集", "拒答阈值标定", "生成子集"},
    "embed_revision": {"重建索引", "检索全集"},
    "normalize": {"重建索引", "检索全集"},
    "vector_precision": {"重建索引", "检索全集"},
    "current_only_when_no_version": {"检索全集", "版本分组"},
    "rule_extract_filter": {"检索全集", "版本分组", "权限反向测试"},
    "route_sparse_on_code_or_version": {"检索全集", "版本分组", "拒答阈值标定"},
    "rerank": {"检索全集", "时延"},
    "summary_index": {"重建索引", "检索全集", "时延"},
    "evidence_docs": {"组装扫描", "生成子集", "成本"},
    "refusal_threshold": {"无答案集", "有答案误拒"},
    "generation_model": {"生成全集", "无答案集", "裁判校准", "注入用例", "成本", "时延"},
}


def regression_plan(old: CaseConfig, new: CaseConfig) -> dict:
    diff = change_scope(old, new)
    unknown = [f for f in diff["changed"] if f not in IMPACT]
    if unknown:
        raise KeyError(f"字段没有登记影响范围：{unknown}")
    return {**diff, "run": sorted(set().union(*(IMPACT[f] for f in diff["changed"])) if diff["changed"] else set()),
            "single_variable": len(diff["changed"]) <= 1}
