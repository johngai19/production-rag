"""拒答：由检索侧的程序信号触发，先于生成。

触发条件：候选集为空、过滤之后没有结果、最高相关分数低于校准阈值（阈值在第 12 章用
有答案与无答案的问题校准）。拒答文案固定开头，便于程序检出；结构化的拒答记录供
人工接管队列与补文档优先级使用。
"""

from __future__ import annotations

from dataclasses import dataclass

# English translation of the template (the Chinese string below is the one that runs):
# "Insufficient evidence to answer. The documents contain nothing on {missing}. {nearby}For further help, contact technical support."
REFUSAL_TEMPLATE = "证据不足，无法回答。资料中没有{missing}的内容。{nearby}如需进一步帮助，请联系技术支持。"


@dataclass
class RetrievalSignal:
    candidates: int
    max_score: float
    filtered_empty: bool = False


def should_refuse(sig: RetrievalSignal, threshold: float) -> tuple[bool, str]:
    if sig.candidates == 0:
        return True, "no_candidates"
    if sig.filtered_empty:
        return True, "filtered_empty"
    if sig.max_score < threshold:
        return True, "score_below_threshold"
    return False, ""


def refusal_record(question: str, missing: list[str], covered: list[str], sig: RetrievalSignal,
                   trigger: str, queue: str = "maintenance_docs") -> dict:
    return {"question": question, "status": "refused", "missing": missing, "covered": covered,
            "handoff": True, "retrieval_signal": {"candidates": sig.candidates, "max_score": round(sig.max_score, 3),
                                                   "trigger": trigger}, "queue": queue}
