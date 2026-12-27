"""标识符规范化：把用户手输的型号、故障码、版本号还原成名录中的写法。

三步：全角转半角并统一连字符；用宽松正则找出候选片段；候选片段去掉分隔符后与名录精确匹配。
匹配不上的片段保持原样，并列入 unmatched 交给日志。不做编辑距离纠错：型号之间往往只差一个字符，
自动改成最接近的型号会把问题改成另一台设备。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_DASH = re.compile("[‐-―−﹘﹣－_]")
_LOOSE_MODEL = re.compile(r"(?<![A-Za-z0-9])HY[\s\-]*([A-Za-z])[\s\-]*(\d{2,3})(?![0-9A-Za-z])", re.I)
_BARE_MODEL = re.compile(r"(?<![A-Za-z0-9\-])([A-Za-z])[\s\-]?(\d{2,3})(?![0-9A-Za-z\-.])")
_LOOSE_CODE = re.compile(r"(?<![A-Za-z0-9])E[\s\-]*([KBD])[\s\-]*(\d{2})(?![0-9])", re.I)
_LOOSE_VER = re.compile(r"(?<![A-Za-z0-9.])(?:[Vv]\s*)?(\d)\.(\d)(?=\s*版)|(?<![A-Za-z0-9.])[Vv]\s*(\d)\.(\d)(?![\d.])")


@dataclass
class Normalized:
    text: str
    changed: list[tuple[str, str]] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)


class IdentifierNormalizer:
    def __init__(self, models: set[str], codes: set[str], versions: set[str], bare: bool = False):
        """bare=True 时，漏写前缀的型号（「D200」）在名录中恰有一个对应时也补全。"""
        self.catalog = {"model": models, "code": codes, "version": versions}
        self.bare = bare

    def __call__(self, q: str) -> Normalized:
        out = Normalized(_DASH.sub("-", unicodedata.normalize("NFKC", q)))

        def fix(kind: str, build):
            def sub(m: re.Match) -> str:
                raw, cand = m.group(0), build(m)
                if cand not in self.catalog[kind]:
                    out.unmatched.append(raw)
                    return raw
                if raw != cand:
                    out.changed.append((raw, cand))
                return cand
            return sub

        out.text = _LOOSE_MODEL.sub(fix("model", lambda m: f"HY-{m[1].upper()}{m[2]}"), out.text)
        if self.bare:
            def restore(m: re.Match) -> str:
                cand = f"HY-{m[1].upper()}{m[2]}"
                if cand not in self.catalog["model"]:
                    return m[0]                                  # 不在名录中的不列入未匹配：可能只是普通编号
                out.changed.append((m[0], cand))
                return cand
            out.text = _BARE_MODEL.sub(restore, out.text)
        out.text = _LOOSE_CODE.sub(fix("code", lambda m: f"E{m[1].upper()}{m[2]}"), out.text)
        out.text = _LOOSE_VER.sub(fix("version", lambda m: f"V{m[1] or m[3]}.{m[2] or m[4]}"), out.text)
        return out
