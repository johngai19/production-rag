"""多轮会话的历史预算：保留最近若干轮原文，更早的轮次只留问题与结论，仍超出时从最早的丢弃。"""

from __future__ import annotations

from dataclasses import dataclass

from .pipeline import approx_tokens


@dataclass
class Turn:
    n: int
    question: str
    answer: str
    conclusion: str           # 结构化答案的结论字段
    pinned: bool = False      # 含用户确认过的条件（型号、版本、工况），不丢弃


def fit_history(turns: list[Turn], budget: int, keep_full: int = 2) -> tuple[list[str], dict[int, str]]:
    """返回按时间顺序排列的历史文本与每一轮的去向（full / brief / dropped）。"""
    full = {t.n for t in turns[-keep_full:]} if keep_full else set()
    form = {t.n: ("full" if t.n in full else "brief") for t in turns}

    def text(t: Turn) -> str:
        return f"问：{t.question}\n答：{t.answer if form[t.n] == 'full' else t.conclusion}"

    def total() -> int:
        return sum(approx_tokens(text(t)) for t in turns if form[t.n] != "dropped")

    for t in turns:                                       # 先把较早的完整轮次压成结论
        if total() <= budget:
            break
        if form[t.n] == "full" and t is not turns[-1]:
            form[t.n] = "brief"
    for t in turns:                                       # 再从最早的未保底轮次开始丢弃
        if total() <= budget:
            break
        if not t.pinned and t is not turns[-1]:
            form[t.n] = "dropped"
    return [text(t) for t in turns if form[t.n] != "dropped"], form
