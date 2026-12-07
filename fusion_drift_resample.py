#!/usr/bin/env python3
"""第 6 章 S19：融合权重对问题构成漂移的敏感度（离线重采样）。

输入为 runs/hybrid-bench.json 的加权分数融合扫描（最小最大归一化，
w 按 0.1 步长），其中事实、故障、版本三类各自的 R@1 在 w 档上已给出。
对三种构成做重加权：原构成（事实 50%、故障 25%、版本 25%）、
版本型占比升至 50%、事实型占比升至 70%，另给版本型占比 80% 的极端
构成。报告每种构成下各 w 档的重加权 R@1 与最优区间。
用法：python fusion_drift_resample.py --in runs/hybrid-bench.json \
        --out runs/fusion-drift-resample.json
"""
import argparse
import json
from pathlib import Path

MIXES = {
    "original_fact50_fault25_version25": {"fact": 0.50, "fault": 0.25, "version": 0.25},
    "version_heavy_fact30_fault20_version50": {"fact": 0.30, "fault": 0.20, "version": 0.50},
    "fact_heavy_fact70_fault15_version15": {"fact": 0.70, "fault": 0.15, "version": 0.15},
    "version_extreme_fact10_fault10_version80": {"fact": 0.10, "fault": 0.10, "version": 0.80},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="runs/hybrid-bench.json")
    ap.add_argument("--out", default="runs/fusion-drift-resample.json")
    args = ap.parse_args()

    d = json.loads(Path(args.inp).read_text(encoding="utf-8"))
    wf = {k: v for k, v in d["weighted_fusion_scan"].items() if k.startswith("minmax")}
    result = {"source": args.inp, "mixes": {}}
    for name, mix in MIXES.items():
        per_w = {}
        for key, v in sorted(wf.items(), key=lambda kv: float(kv[0].split("=")[-1])):
            w = float(key.split("=")[-1])
            r1 = sum(mix[t] * v[t]["R@1"] for t in ("fact", "fault", "version"))
            per_w[str(w)] = round(r1, 4)
        best = max(per_w.values())
        plateau = [w for w, r in per_w.items() if r == best]
        result["mixes"][name] = {"mix": mix, "R@1_by_w": per_w,
                                 "best_R@1": best, "plateau_w": plateau}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
