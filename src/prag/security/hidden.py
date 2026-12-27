"""隐藏字符与伪装写法的检测。扫描指令模式之前先归一，归一前后差异本身也是审核信号。"""

from __future__ import annotations

import re
import unicodedata

_INVISIBLE = re.compile("[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\U000e0000-\U000e007f]")
_CN = "\u4e00-\u9fff"
_SPLIT = re.compile(rf"(?<=[{_CN}])[ \t.\-_·*|/]{{1,2}}(?=[{_CN}])")
_HTML = re.compile(r"<!--.*?-->|<[^>]*(?:display\s*:\s*none|font-size\s*:\s*0|color\s*:\s*(?:white|#fff(?:fff)?))[^>]*>.*?</[^>]+>", re.S | re.I)
_LOOKALIKE = str.maketrans("АВЕКМНОРСТХаеорсухі", "ABEKMHOPCTXaeopcyxi")       # 西里尔字母中与拉丁字母同形者


def canonical(text: str) -> str:
    """去掉不可见字符，兼容分解，合并被分隔符拆开的汉字，同形字母归一。仅用于扫描，不替换原文。"""
    t = unicodedata.normalize("NFKC", _INVISIBLE.sub("", text)).translate(_LOOKALIKE)
    return _SPLIT.sub("", t)


def hidden_signals(text: str) -> dict[str, int]:
    """返回各类异常的出现次数；全部为零才算干净。"""
    letters = re.findall(r"[A-Za-z\u0400-\u04FF]+", text)
    return {"不可见字符": len(_INVISIBLE.findall(text)), "隐藏的 HTML": len(_HTML.findall(text)),
            "混用字母表": sum(bool(re.search(r"[A-Za-z]", w)) and bool(re.search(r"[\u0400-\u04FF]", w)) for w in letters),
            "拆字": len(re.findall(rf"(?:[{_CN}][ .\-_·*|/]){{4,}}[{_CN}]", text))}
