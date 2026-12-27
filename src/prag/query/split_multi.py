"""并列问题的规则拆分：一句话问两件事时拆成两条，各自补全共同的限定条件。"""

from __future__ import annotations

import re

MODEL = re.compile(r"HY-[A-Z]\d+")
VERSION = re.compile(r"按\s*V\d+\.\d+\s*版手册，?")
SEP = re.compile(r"，(?:另外|还有|以及)|[；;？?]|，?(?:以及|和|与)(?=[^，。？?]*(?:周期|扭矩|处理|故障))")


COMPARE = re.compile(r"差别|区别|不同|对比|相比|哪个|哪一个|更[长短大小高低]")


def split_question(q: str) -> list[str]:
    """拆不开就原样返回。每一段缺少型号时补上前面最近出现的型号，缺少版本限定时补上句首的版本限定。"""
    if COMPARE.search(q):                                # 比较型问题保持完整，由分解步骤按对象分别取证
        return [q]
    ver = VERSION.search(q)
    body = VERSION.sub("", q)
    parts = [p.strip(" ，？?") for p in SEP.split(body) if p and p.strip(" ，？?")]
    if len(parts) < 2:
        return [q]
    tail = "周期是多少" if "周期" in parts[-1] else "应为多少" if "扭矩" in parts[-1] else ""
    out, model = [], None
    for p in parts:
        m = MODEL.search(p)
        model = m[0] if m else model
        if not m and model:
            p = f"{model} 的{p}"
        if tail and not re.search(r"多少|如何|怎么|处理", p):
            p += tail if tail not in p and "周期" not in p and "扭矩" not in p else "是多少"
        out.append((ver[0] if ver else "") + p + "？")
    return out
