"""第 7 章补充实验：规则抽取在表述变体上的抽出率。对每条问题施加八种变体，比较直接抽取与规范化后抽取。"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.query.extract import extract_by_rule, FAULT_CODE_RE
from prag.query.normalize_ids import IdentifierNormalizer
docs = load_corpus("data/corpus"); qs = load_evalset("data/eval.jsonl")
nz = IdentifierNormalizer({d.model for d in docs}, {c for d in docs for c in re.findall(r"E[KBD]\d{2}", d.text)}, {d.version for d in docs})
V = {"原问题": lambda q: q, "型号小写": lambda q: re.sub(r"HY-[A-Z]", lambda m: m[0].lower(), q), "型号去连字符": lambda q: q.replace("HY-", "HY"), "型号加空格": lambda q: re.sub(r"HY-([A-Z])(\d+)", r"HY \1 \2", q),
     "全角": lambda q: re.sub(r"[A-Z0-9\-.]", lambda m: chr(ord(m[0]) + 0xFEE0), q), "版本去字母": lambda q: re.sub(r"V(\d\.\d)", r"\1", q), "版本小写": lambda q: re.sub(r"V(\d\.\d)", r"v\1", q), "故障码加连字符": lambda q: re.sub(r"E([KBD])(\d\d)", r"E\1-\2", q), "口语替换": lambda q: q.replace("周期是多少", "多久换一次").replace("故障码 ", "").replace("紧固扭矩应为多少", "要拧多紧")}
out = {}
for name, f in V.items():
    row = {}
    for how, pre in (("直接抽取", lambda x: x), ("规范化后抽取", lambda x: nz(x).text)):
        n = {"型号": [0, 0], "版本": [0, 0], "故障码": [0, 0], "文档类型": [0, 0]}
        for q in qs:
            t = extract_by_rule(q.q); g = extract_by_rule(pre(f(q.q))); c = FAULT_CODE_RE.search(q.q); c2 = FAULT_CODE_RE.search(pre(f(q.q)))
            for k, a, b in (("型号", t["product"], g["product"]), ("版本", t["version"], g["version"]), ("故障码", c and c[0], c2 and c2[0]), ("文档类型", t["type"], g["type"])):
                if a: n[k][1] += 1; n[k][0] += a == b
        row[how] = {k: f"{a}/{b}" for k, (a, b) in n.items()}
    out[name] = row
Path("runs/extract_variants.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))
