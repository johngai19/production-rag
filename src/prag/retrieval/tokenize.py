"""中文检索分词。

型号（HY-B350）、故障码（EK03）、文档编号（NOT-023）这类强标识符先用
正则整体抽出、作为单个词项保留，其余文本交给 jieba 分词。直接交给 jieba
时，「HY-B350」会被拆成「HY」「-」「B350」，型号之间的区分度大幅下降。
"""

from __future__ import annotations

import re

import jieba

jieba.setLogLevel(60)
_STRONG = re.compile(r"HY-[A-Z]\d+|(?:MAN|PRO|NOT|TAB|LST|CLU)-\d{3}|E[KBD]\d{2}|V\d+\.\d+")
_PUNCT = re.compile(r"^[\s\W_]+$")


def tokenize(text: str, keep_strong: bool = True) -> list[str]:
    tokens: list[str] = []
    pos = 0
    pattern = _STRONG if keep_strong else re.compile(r"(?!)")
    for m in pattern.finditer(text):
        tokens += [t for t in jieba.lcut_for_search(text[pos:m.start()]) if not _PUNCT.match(t)]
        tokens.append(m.group(0))
        pos = m.end()
    tokens += [t for t in jieba.lcut_for_search(text[pos:]) if not _PUNCT.match(t)]
    return [t.lower() for t in tokens]
