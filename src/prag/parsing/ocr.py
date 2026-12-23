"""OCR 路线：页面渲染成图像，再由 RapidOCR 识别，保留每行置信度。

扫描件没有文本层，只能走这条路线。识别结果交给下游之前要过三道检查：
页平均置信度低于阈值的页进入人工队列；型号、故障码、单位按词表做近似
纠正与合法性校验；识别空洞显式标记，不用上下文猜补。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pymupdf


@dataclass
class OcrLine:
    text: str
    conf: float


@dataclass
class OcrPage:
    page: int
    lines: list[OcrLine] = field(default_factory=list)

    @property
    def mean_conf(self) -> float:
        return sum(l.conf for l in self.lines) / len(self.lines) if self.lines else 0.0

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines)


class OcrPipeline:
    """渲染与识别。引擎在构造时加载一次，批量处理时复用。"""

    def __init__(self, dpi: int = 300, min_page_conf: float = 0.85):
        from rapidocr import RapidOCR

        self.engine = RapidOCR()
        self.dpi = dpi
        self.min_page_conf = min_page_conf

    def _page_image(self, page: pymupdf.Page) -> np.ndarray:
        # alpha=False 保证输出三通道 RGB；带透明通道的四通道图像会让识别结果失真
        pix = page.get_pixmap(dpi=self.dpi, alpha=False, colorspace=pymupdf.csRGB)
        return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)

    def run(self, pdf_path: str) -> list[OcrPage]:
        pages: list[OcrPage] = []
        with pymupdf.open(pdf_path) as doc:
            for page in doc:
                result = self.engine(self._page_image(page))
                txts = result.txts or ()
                scores = result.scores or ()
                pages.append(OcrPage(page.number, [OcrLine(t, float(c)) for t, c in zip(txts, scores)]))
        return pages

    def review_queue(self, pages: list[OcrPage]) -> list[int]:
        """返回需要人工复核的页码：无识别结果，或页平均置信度低于阈值。"""
        return [p.page for p in pages if not p.lines or p.mean_conf < self.min_page_conf]


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_CONFUSABLE = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "Z": "2"})


def _canonical(token: str) -> str:
    """把编号数字段中 OCR 常见的形近字母换回数字：HY-K7S → HY-K75，EK0l → EK01。"""
    if token.startswith("HY-"):
        return token[:4] + token[4:].translate(_CONFUSABLE)
    return token[:2] + token[2:].translate(_CONFUSABLE)


def correct_terms(text: str, vocabulary: list[str], max_dist: int = 1) -> tuple[str, list[tuple[str, str]]]:
    """按领域词表纠正近似拼写（如 HY-K7S → HY-K75），返回纠正后的文本与纠正记录。

    先按形近字符表做确定性还原；还原后仍不在词表中的，只纠正与词表中唯一一个
    词条编辑距离不超过 max_dist 的片段。与多个词条同样接近时不纠正，留给人工
    复核，避免把一个型号「纠正」成另一个型号。
    """
    import re

    fixes: list[tuple[str, str]] = []
    pattern = re.compile(r"HY-[A-Z0-9]{2,4}|E[KBD][0-9OSl]{2}")

    def fix(m: re.Match) -> str:
        token = m.group(0)
        if token in vocabulary:
            return token
        canon = _canonical(token)
        if canon in vocabulary:
            fixes.append((token, canon))
            return canon
        near = [v for v in vocabulary if len(v) == len(token) and _edit_distance(v, token) <= max_dist]
        if len(near) == 1:
            fixes.append((token, near[0]))
            return near[0]
        return token

    return pattern.sub(fix, text), fixes
