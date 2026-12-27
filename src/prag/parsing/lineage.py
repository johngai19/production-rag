"""数据血缘：从答案引用的块一路回到原始文件，以及由原始文件查出受影响的下游产物。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Edge:
    child: str            # 下游产物标识，如 chunk:MAN-097#1
    parent: str           # 上游产物标识，如 parsed:MAN-097@batch-07
    process: str          # 产生它的处理与版本，如 chunk@section-v3


class Lineage:
    def __init__(self) -> None:
        self.up: dict[str, list[Edge]] = defaultdict(list)
        self.down: dict[str, list[Edge]] = defaultdict(list)

    def add(self, child: str, parent: str, process: str) -> None:
        e = Edge(child, parent, process)
        self.up[child].append(e)
        self.down[parent].append(e)

    def trace(self, node: str) -> list[Edge]:
        """自下而上，直到没有上游。"""
        out, todo, seen = [], [node], {node}
        while todo:
            for e in self.up.get(todo.pop(0), []):
                out.append(e)
                if e.parent not in seen:
                    seen.add(e.parent)
                    todo.append(e.parent)
        return out

    def affected(self, node: str, prefix: str = "") -> list[str]:
        """自上而下，返回受影响的全部下游产物，可按前缀筛选（如 answer:）。"""
        out, todo = set(), [node]
        while todo:
            for e in self.down.get(todo.pop(), []):
                if e.child not in out:
                    out.add(e.child)
                    todo.append(e.child)
        return sorted(x for x in out if x.startswith(prefix))
