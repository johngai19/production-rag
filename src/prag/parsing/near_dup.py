"""SimHash 近重复检查：64 位指纹，按汉明距离归并。用于入库时发现副本与仅差标识符的文档。"""

from __future__ import annotations

import hashlib
import re
import unicodedata

IDENT = re.compile(r"HY-[A-Z]\d+|V\d+\.\d+|(?:MAN|PRO|NOT)-\d+|\d{4}-\d{2}-\d{2}|E[KBD]\d{2}")


def simhash(text: str, n: int = 4) -> int:
    t = re.sub(r"\s+", "", text)
    acc = [0] * 64
    for g in {t[i:i + n] for i in range(max(1, len(t) - n + 1))}:
        h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big")
        for b in range(64):
            acc[b] += 1 if h >> b & 1 else -1
    return sum(1 << b for b in range(64) if acc[b] > 0)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def key_facts(text: str) -> tuple[str, ...]:
    """决定两篇文档能否视为副本的字段：标识符与带单位的数值。任何一项不同，就不是副本。"""
    nums = re.findall(r"\d+(?:\.\d+)?\s*(?:小时|个月|N·m|MPa|MΩ|mm|mg/m³)", text)
    return tuple(sorted(set(IDENT.findall(text)) | {re.sub(r"\s", "", x) for x in nums}))


def canonical(text: str) -> str:
    """比较之前的规范化：统一全角与半角，去掉全部空白。只用于比较，不改动入库的文本。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def classify(a: str, b: str, max_distance: int = 6) -> str:
    """副本；仅标识符或数值不同；不相似。"""
    if hamming(simhash(a), simhash(b)) > max_distance:
        return "不相似"
    return "副本" if key_facts(a) == key_facts(b) else "同模板，事实不同"
