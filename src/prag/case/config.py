"""案例一的管线配置：一个不可变的配置对象，加上变更范围的判定。

开关一律用布尔值，不用字符串哨兵（"pending" 这类非空字符串在 if 判断中为真，会把关闭的功能当成开启）。
配置对象不可变，每次变更生成新对象并带上新的版本号，避免多个调用方共享同一个可变的默认字典。
整篇级字段的变更要重建索引并过评估门禁；请求级字段的变更不重建索引，走灰度与观察窗。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

# 改动这些字段，索引中的向量或块就要重建
INDEX_LEVEL_FIELDS = frozenset({"chunking", "embed_model", "embed_revision", "normalize", "vector_precision"})


@dataclass(frozen=True)
class CaseConfig:
    version: str = "case1-2026-12-01"
    chunking: str = "whole_doc"                 # whole-document chunking (Chapter 13)
    embed_model: str = "BAAI/bge-m3"
    embed_revision: str = "pinned"              # write the repository revision in an actual deployment (Appendix A)
    normalize: bool = True
    vector_precision: str = "fp32"
    current_only_when_no_version: bool = True   # recency handling
    rule_extract_filter: bool = True            # rule-based extraction and filtering of model and version
    route_sparse_on_code_or_version: bool = True
    rerank: bool = False                        # connection point of Chapter 8 kept, off by default
    summary_index: bool = False                 # generated indexes not enabled (Chapter 13)
    evidence_docs: int = 3
    refusal_threshold: float = 0.30
    generation_model: str = "lfm3:1.7b"

    def with_changes(self, version: str, **changes) -> "CaseConfig":
        if not version or version == self.version:
            raise ValueError("每次变更都要给出新的版本号")
        return replace(self, version=version, **changes)


def change_scope(old: CaseConfig, new: CaseConfig) -> dict:
    """列出两个配置之间改动的字段，并判定变更的范围：index（重建加门禁）或 request（灰度加观察窗）。"""
    a, b = asdict(old), asdict(new)
    changed = sorted(k for k in a if k != "version" and a[k] != b[k])
    scope = "index" if any(k in INDEX_LEVEL_FIELDS for k in changed) else ("request" if changed else "none")
    return {"changed": changed, "scope": scope}
