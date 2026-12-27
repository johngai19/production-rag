"""提示各段的排列次序对前缀缓存的影响：统计相邻两次请求的公共前缀。"""

from __future__ import annotations

from collections.abc import Sequence


def common_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def reuse_ratio(prompts: Sequence[str], keep_last: int = 1, min_len: int = 0) -> float:
    """每个提示与它之前 keep_last 个提示中最长的公共前缀，占全部输入字符的比例。短于 min_len 的不计（服务端通常有最小长度）。"""
    hit = total = 0
    for i, p in enumerate(prompts):
        total += len(p)
        best = max((common_prefix(p, q) for q in prompts[max(0, i - keep_last):i]), default=0)
        hit += best if best >= min_len else 0
    return hit / total if total else 0.0
