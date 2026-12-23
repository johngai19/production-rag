"""在同一设置下评估 Qwen3-Embedding-0.6B（现行开源嵌入模型），与表 4-1 的三个 bge 模型对照。

Qwen3-Embedding 的查询侧需要任务指令（模型卡给出的格式为 "Instruct: {任务}\nQuery:{问题}"），
文档侧不加；输出维度 1,024，向量做 L2 归一化。分别测有指令与无指令两种查询写法。

用法：python scripts/eval_qwen3_embedding.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TASK = "Given a question about equipment maintenance, retrieve the manual, procedure or notice that answers it"


def main() -> None:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu", model_kwargs={"dtype": "float32"})
    model.max_seq_length = 512
    docs = load_corpus(ROOT / "data/corpus")
    chunks = [c for d in docs for c in chunk_document(d, "whole")]
    qs = load_evalset(ROOT / "data/eval.jsonl")
    dv = model.encode([c.embed_text for c in chunks], batch_size=8, normalize_embeddings=True)
    out = {}
    for label, texts in [("指令", [f"Instruct: {TASK}\nQuery:{q.q}" for q in qs]), ("无指令", [q.q for q in qs])]:
        qv = model.encode(texts, batch_size=8, normalize_embeddings=True)
        ranks, by_type = [], {}
        for i, q in enumerate(qs):
            order = np.argsort(-(dv @ qv[i]))
            r = first_gold_rank([chunks[j].doc_id in q.gold for j in order[:100]])
            ranks.append(r)
            by_type.setdefault(q.type, []).append(r)
        out[label] = {"all": summarize(ranks), **{t: summarize(v) for t, v in by_type.items()}}
        print("Qwen3-Embedding-0.6B", label, json.dumps(out[label], ensure_ascii=False), flush=True)
    Path("runs/qwen3_embedding.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
