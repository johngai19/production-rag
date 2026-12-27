"""第 12 章补充实验：kappa 随类别占比的变化、裁判误差修正、反复查看数据的误报率。"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.judge.correction import corrected_interval, rogan_gladen
from prag.judge.experiment import peeking_false_positive, srm_p_value
out = {}
def kap(p, se, sp):
    tp, fp = p * se, (1 - p) * (1 - sp); pos = tp + fp; po = tp + (1 - p) * sp; pe = p * pos + (1 - p) * (1 - pos); return round(po, 3), round((po - pe) / (1 - pe), 3)
out["kappa"] = {str(p): dict(zip(("一致率", "kappa"), kap(p, .92, .80))) for p in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98)}
out["correct"] = {f"真实 {t}": {"裁判给出": round(t * .95 + (1 - t) * .30, 3), "修正后": round(rogan_gladen(t * .95 + (1 - t) * .30, .95, .70), 3)} for t in (0.95, 0.9, 0.8, 0.6)}
out["interval"] = {k: [round(x, 3) for x in corrected_interval(*v)] for k, v in {"校准 60+40": (410, 500, 57, 60, 28, 40), "校准 300+200": (410, 500, 285, 300, 140, 200), "校准 60+40，线上 5000": (4100, 5000, 57, 60, 28, 40)}.items()}
out["peek"] = {str(k): round(peeking_false_positive(k, 6000), 3) for k in (1, 2, 5, 10, 14, 30)}
# 使误报回到 5% 所需的统一界限（Pocock 型）
out["pocock"] = {}
for k in (5, 14):
    z = 1.96
    while peeking_false_positive(k, 6000, z=z, trials=20000) > 0.05: z += 0.02
    out["pocock"][str(k)] = round(z, 2)
out["srm"] = {f"{a}:{b}": round(srm_p_value(a, b), 5) for a, b in ((5050, 4950), (5100, 4900), (5200, 4800), (50500, 49500))}
Path("runs/judge_extras.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))
