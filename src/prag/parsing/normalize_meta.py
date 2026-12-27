"""日期与版本号的归一。无法确定的取值返回 None 并给出原因，不做猜测。"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata

_FULL = re.compile(r"(\d{4})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})\s*日?")
_MONTH = re.compile(r"(\d{4})\s*[-/.年]\s*(\d{1,2})\s*月?$")
_COMPACT = re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)")
_VER = re.compile(r"(?:V|版本|Rev\.?|第)?\s*(\d+)(?:\.(\d+))?\s*版?", re.I)


def normalize_date(raw: str) -> tuple[str | None, str]:
    s = unicodedata.normalize("NFKC", raw).strip()
    m = _FULL.search(s) or _COMPACT.search(s)
    if m:
        try:
            return dt.date(*map(int, m.groups())).isoformat(), "ok"
        except ValueError:
            return None, "日期不存在"
    if _MONTH.search(s):
        return None, "只有年月"
    if re.search(r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}", s):
        return None, "年月日次序不明"
    return None, "无法识别"


def normalize_version(raw: str) -> tuple[str | None, str]:
    s = unicodedata.normalize("NFKC", raw).strip()
    m = _VER.fullmatch(s)
    if not m:
        return None, "无法识别"
    return f"V{int(m[1])}.{int(m[2] or 0)}", "ok" if m[2] else "补零"
