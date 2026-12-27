"""流式输出下的逐句校验：句子完整之后先校验再放行，未通过的句子不展示。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator

from .citations import check_answer

_END = "。！？\n"


@dataclass
class StreamGuard:
    evidence: list[str]
    released: list[str] = field(default_factory=list)
    withheld: list[tuple[str, str]] = field(default_factory=list)

    def _judge(self, sent: str) -> str | None:
        rows = check_answer(sent, self.evidence)["sentences"]
        bad = [r["status"] for r in rows if r["status"] != "supported"]
        return bad[0] if bad else None

    def __call__(self, tokens: Iterable[str]) -> Iterator[str]:
        buf = ""
        for t in tokens:
            buf += t
            while (i := next((k for k, c in enumerate(buf) if c in _END), -1)) >= 0:
                j = i + 1
                rest = buf[j:].lstrip(" ")
                if not rest or (rest.startswith("[") and "]" not in rest):
                    break                                  # 编号可能写在句号之后，等下一个词元
                if rest.startswith("[E"):
                    j = buf.index("]", j) + 1
                sent, buf = buf[:j], buf[j:]
                yield from self._emit(sent)
        if buf.strip():
            yield from self._emit(buf)

    def _emit(self, sent: str) -> Iterator[str]:
        reason = self._judge(sent) if sent.strip() else None
        if reason:
            self.withheld.append((sent.strip(), reason))
        else:
            self.released.append(sent)
            yield sent
