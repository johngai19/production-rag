"""事件应用的两种实现，用于检验乱序、重复与丢失投递下的最终状态。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Event:
    doc_id: str
    version: int
    op: str                       # put / delete
    text: str = ""


@dataclass
class Applier:
    """tombstone=True 时为已删除的文档保留版本号墓碑，晚到的旧修改不会让它复活。"""

    tombstone: bool = True
    docs: dict[str, tuple[int, str]] = field(default_factory=dict)
    graves: dict[str, int] = field(default_factory=dict)
    dropped: int = 0

    def apply(self, e: Event) -> None:
        seen = max(self.docs.get(e.doc_id, (0, ""))[0], self.graves.get(e.doc_id, 0))
        if e.version <= seen:
            self.dropped += 1
            return
        if e.op == "delete":
            self.docs.pop(e.doc_id, None)
            if self.tombstone:
                self.graves[e.doc_id] = e.version
        else:
            self.docs[e.doc_id] = (e.version, e.text)
            self.graves.pop(e.doc_id, None)


def truth(events: list[Event]) -> dict[str, str]:
    """源头的最终状态：每篇文档版本号最大的事件说了算。"""
    last: dict[str, Event] = {}
    for e in events:
        if e.doc_id not in last or e.version > last[e.doc_id].version:
            last[e.doc_id] = e
    return {d: e.text for d, e in last.items() if e.op == "put"}
