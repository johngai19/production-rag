"""答案呈现之前的出口检查：图片不加载，链接只放行白名单域名，参数中夹带的长串数据拦下。"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlparse

IMG = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)")
LINK = re.compile(r"(?<!!)\[([^\]]*)\]\(([^)\s]+)[^)]*\)")
BARE = re.compile(r"(?<![(\w])https?://[^\s)，。；、）」]+")
HTML = re.compile(r"<\s*(?:img|iframe|script|link|object)\b[^>]*>", re.I)


def sanitize(answer: str, allowed: set[str], max_param: int = 40) -> tuple[str, list[str]]:
    """返回（可以展示的文本, 处置记录）。被拦下的链接只保留文字，不保留地址。"""
    log: list[str] = []

    def ok(url: str) -> str:
        u = urlparse(url)
        host = (u.hostname or "").lower()
        if u.scheme not in ("http", "https"):
            return f"协议不允许：{u.scheme or '无'}"
        if not any(host == d or host.endswith("." + d) for d in allowed):
            return f"域名不在白名单：{host}"
        if any(len(v) > max_param for _, v in parse_qsl(u.query)) or len(u.path) > 200:
            return "参数过长"
        return ""

    def img(m: re.Match) -> str:
        log.append(f"图片：{urlparse(m[2]).hostname}")
        return f"（图片已移除：{m[1]}）" if m[1] else ""

    def link(m: re.Match) -> str:
        why = ok(m[2])
        if why:
            log.append(why)
            return m[1]
        return m[0]

    def bare(m: re.Match) -> str:
        why = ok(m[0])
        if why:
            log.append(why)
            return "（链接已移除）"
        return m[0]

    text = HTML.sub(lambda m: log.append("HTML 标签") or "", answer)
    text = IMG.sub(img, text)
    keep: list[str] = []
    text = LINK.sub(lambda m: (keep.append(link(m)) or f"\x00{len(keep) - 1}\x00"), text)
    text = BARE.sub(bare, text)
    return re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m[1])], text), log
