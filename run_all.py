#!/usr/bin/env python3
"""合并运行器：单进程加载一次嵌入模型，依次跑 multihop、pc_fix、gen-index 三个评估。

三个脚本各自调用 SentenceTransformer(...)，这里用单例工厂把模型实例
共享给它们，避免在内存紧张的机器上重复加载。每个脚本的结果在完成时
立即落盘，单个脚本失败不影响其余脚本的执行。
"""
import runpy
import sys

import sentence_transformers as st

_real = st.SentenceTransformer
_singleton: dict = {}


def _factory(name, *a, **kw):
    if name not in _singleton:
        _singleton[name] = _real(name, *a, **kw)
    return _singleton[name]


st.SentenceTransformer = _factory

JOBS = [
    ("multihop_walk.py", ["multihop_walk.py", "--out", "runs/multihop.json"]),
    ("pc_fix.py", ["pc_fix.py", "--out", "runs/parent-child.json"]),
    ("eval_gen_index.py", ["eval_gen_index.py", "--gen-index",
                           "runs/gen-index-source.json", "--out", "runs/gen-index.json"]),
]

for script, argv in JOBS:
    sys.argv = argv
    print(f"JOB-START {script}", flush=True)
    try:
        runpy.run_path(script, run_name="__main__")
        print(f"JOB-DONE {script}", flush=True)
    except SystemExit as e:
        print(f"JOB-EXIT {script} code={e.code}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"JOB-FAIL {script}: {e!r}", flush=True)
print("ALL-DONE", flush=True)
