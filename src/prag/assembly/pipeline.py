"""组装流水线。每一步的输入输出都是块列表，每个候选块的去向（保留、合并、去重、截断、
保底）写入组装日志，去向是封闭集合，每种去向对应一条规则。执行顺序固定：
排序 → 冲突检测 → 相邻合并 → 去重（冲突组双方都保留）→ 强标识符保底 → 截断 → 呈现。
截断放在最后，统一守住证据预算。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

DECISIONS = {"kept", "merged", "deduped", "expanded", "truncated", "pinned", "expired"}
_STRONG = re.compile(r"HY-[A-Z]\d+|E[KBD]\d{2}|(?:MAN|PRO|NOT)-\d{3}")


def approx_tokens(text: str) -> int:
    """近似词元数：汉字按 1、其他连续字母数字按 1 计。用于预算，不用于计费。"""
    return len(re.findall(r"[一-鿿]|[A-Za-z0-9.\-]+", text))


@dataclass
class Block:
    block_id: str
    doc_id: str
    seq: int                  # 块在文档中的序号
    text: str
    score: float
    title: str = ""
    version: str = ""
    effective: str = ""
    merged_from: list[str] = field(default_factory=list)


@dataclass
class AssemblyLog:
    entries: dict[str, dict] = field(default_factory=dict)

    def mark(self, block_id: str, decision: str, reason: str, target: str | None = None) -> None:
        """reason 只写规则编号；合并、去重的目标块另记在 target 字段。"""
        assert decision in DECISIONS, decision
        self.entries[block_id] = {"decision": decision, "reason": reason, **({"target": target} if target else {})}


def order_blocks(blocks: list[Block], strategy: str = "score") -> list[Block]:
    """score: descending score; structure: blocks of one document adjacent, by block number within a document, documents by highest score;
    ends: highest-scored blocks at the two ends, lower scores in the middle (for models that use the middle of a long context poorly)."""
    by_score = sorted(blocks, key=lambda b: (-b.score, b.block_id))
    if strategy == "score":
        return by_score
    if strategy == "structure":
        groups: dict[str, list[Block]] = {}
        for b in by_score:
            groups.setdefault(b.doc_id, []).append(b)
        order = sorted(groups.values(), key=lambda g: -max(x.score for x in g))
        return [b for g in order for b in sorted(g, key=lambda x: x.seq)]
    if strategy == "ends":
        head, tail = [], []
        for i, b in enumerate(by_score):
            (head if i % 2 == 0 else tail).append(b)
        return head + tail[::-1]        # 1st place at the beginning, 2nd at the end, lower ranks closer to the middle
    raise ValueError(f"unknown ordering strategy: {strategy}")


def merge_adjacent(blocks: list[Block], log: AssemblyLog) -> list[Block]:
    """Merge selected blocks with adjacent numbers in one document into one continuous text, reuniting conditional and value sentences."""
    out: list[Block] = []
    index = {(b.doc_id, b.seq): b for b in blocks}
    used = set()
    for b in blocks:
        if b.block_id in used:
            continue
        run = [b]
        nxt = index.get((b.doc_id, b.seq + 1))
        while nxt is not None and nxt.block_id not in used:
            run.append(nxt)
            nxt = index.get((b.doc_id, nxt.seq + 1))
        prev = index.get((b.doc_id, b.seq - 1))
        while prev is not None and prev.block_id not in used and prev not in run:
            run.insert(0, prev)
            prev = index.get((b.doc_id, prev.seq - 1))
        if len(run) == 1:
            out.append(b)
            used.add(b.block_id)
            continue
        ids = [x.block_id for x in run]
        used.update(ids)
        for x in run[1:]:
            log.mark(x.block_id, "merged", "merge_adjacent", target=run[0].block_id)
        out.append(Block(run[0].block_id, b.doc_id, run[0].seq, "\n".join(x.text for x in run),
                         max(x.score for x in run), b.title, b.version, b.effective, merged_from=ids))
    return out


def dedup(blocks: list[Block], log: AssemblyLog, conflict_ids: set[str] = frozenset()) -> list[Block]:
    """Delete only blocks with exactly the same body within one document (duplicates produced by overlapping chunks); blocks in a conflict group are always kept.

    Text identical across documents is not deleted: in the running corpus it is mostly the other version for the same model, or a passage shared
    with another machine, with the same body and different metadata, and deleting one loses the evidence of the version or the machine. Deduplicating
    by a similarity threshold deletes facts by mistake on a templated corpus and leaves no trace.
    """
    seen: dict[tuple[str, str], str] = {}
    out = []
    for b in blocks:
        key = (b.doc_id, re.sub(r"\s+", "", b.text))
        if key in seen and b.block_id not in conflict_ids:
            log.mark(b.block_id, "deduped", "dedup_same_doc_text", target=seen[key])
            continue
        seen.setdefault(key, b.block_id)
        out.append(b)
    return out


def pin_strong_identifiers(blocks: list[Block], question: str) -> set[str]:
    """When the strong identifiers of the question (model, fault code, document ID) occur exactly in a block, the block must not be truncated."""
    ids = set(_STRONG.findall(question))
    return {b.block_id for b in blocks if ids and ids <= set(_STRONG.findall(b.title + b.text))}


def truncate(blocks: list[Block], budget_tokens: int, pinned: set[str], log: AssemblyLog,
             max_blocks: int | None = None) -> list[Block]:
    """按顺序累加到预算；保底块优先占用预算。"""
    order = [b for b in blocks if b.block_id in pinned] + [b for b in blocks if b.block_id not in pinned]
    keep, used = [], 0
    for b in order:
        cost = approx_tokens(b.title + b.text)
        over_count = max_blocks is not None and len(keep) >= max_blocks and b.block_id not in pinned
        if (used + cost > budget_tokens and b.block_id not in pinned) or over_count:
            log.mark(b.block_id, "truncated", "trunc_topk" if over_count else "trunc_token_budget")
            continue
        keep.append(b)
        used += cost
        log.mark(b.block_id, *(("pinned", "pin_strong_identifier") if b.block_id in pinned else ("kept", "within_budget")))
    kept_ids = {b.block_id for b in keep}
    return [b for b in blocks if b.block_id in kept_ids]


def render(block: Block, n: int) -> str:
    """标准呈现：编号、文档标题、版本与生效日期、正文。"""
    meta = f"（{block.version}，生效 {block.effective}）" if block.version else ""
    return f"[E{n}] {block.title}{meta}\n{block.text.strip()}"


def assemble(candidates: list[Block], question: str, budget_tokens: int, strategy: str = "score",
             conflict_ids: set[str] = frozenset(), max_blocks: int | None = None) -> tuple[list[str], AssemblyLog]:
    log = AssemblyLog()
    blocks = order_blocks(candidates, strategy)
    blocks = merge_adjacent(blocks, log)
    blocks = dedup(blocks, log, conflict_ids)
    pinned = pin_strong_identifiers(blocks, question)
    blocks = truncate(blocks, budget_tokens, pinned, log, max_blocks)
    return [render(b, i + 1) for i, b in enumerate(blocks)], log
