import json, sys
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
lo, hi, model_name = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rows = [json.loads(x) for x in Path("corpus-10k.jsonl").read_text(encoding="utf-8").splitlines()]
CH = 840
m = SentenceTransformer(model_name)
for s in range(lo * CH, min(hi * CH, len(rows)), CH):
    cf = Path("emb-chunks") / f"chunk-{s:05d}.npy"
    if cf.exists():
        continue
    part = m.encode([r["text"] for r in rows[s:s + CH]], normalize_embeddings=True,
                    batch_size=64, show_progress_bar=False).astype(np.float32)
    np.save(cf, part)
    print(f"chunk {s} saved", flush=True)
print("range done", flush=True)
