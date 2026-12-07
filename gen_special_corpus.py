#!/usr/bin/env python3
"""专项切分语料：表格、编号列表、规程条文三类文档各 12 篇，配套问题各 12 条。

每篇文档包含多个同构条目（表格多行、列表多步、条文多条），问题指向其中
一个条目，答案为该条目的数值或条目全文。通用切分（固定/递归）按字符或
段落落刀，容易把条目拦腰切开或把表头与数据行分开；专项切分按条目边界
落刀（表格逐行重复表头、列表按条目、条文按条）。

用法：python gen_special_corpus.py --out special/
产出：special/corpus/*.md、special/eval.jsonl
"""
import argparse
import json
import random
from pathlib import Path

PRODUCTS = ["HY-K55", "HY-K75", "HY-K110", "HY-B200", "HY-D90", "HY-D200"]
ITEMS = ["润滑油", "冷却液", "空气滤芯", "油气分离滤芯", "皮带", "绝缘电阻"]
PARTS = ["端盖螺栓", "地脚螺栓", "联轴器螺栓", "法兰螺栓"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="special")
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    root = Path(args.out)
    (root / "corpus").mkdir(parents=True, exist_ok=True)
    evals = []

    # 表格类：参数表，问题查某型号某部件的扭矩行
    for i in range(12):
        did = f"TAB-{i + 1:03d}"
        rows = []
        used = rng.sample(PARTS, 3)
        vals = {}
        for part in used:
            v = rng.choice([45, 65, 80, 110, 145, 180, 210, 260])
            vals[part] = v
            rows.append(f"| {part} | {v} N·m | M{10 + rng.randint(0, 6)} |")
        prod = rng.choice(PRODUCTS)
        text = (f"# {prod} 紧固参数表\n\n文档编号：{did}　版本：V1.2\n\n"
                f"## 参数表\n\n| 部件 | 紧固扭矩 | 螺栓规格 |\n|---|---|---|\n"
                + "\n".join(rows)
                + "\n\n## 说明\n\n表中扭矩为干态装配值，涂油装配时按表中值的百分之八十执行。"
                  "复检应在装配完成二十四小时后进行，复检值低于表中值百分之十时重新紧固。\n")
        (root / "corpus" / f"{did}.md").write_text(text, encoding="utf-8")
        part = rng.choice(used)
        evals.append({"qid": f"S{i + 1:03d}", "type": "table",
                      "q": f"{prod} 的{part}紧固扭矩应为多少？",
                      "gold": [did], "answer": f"{vals[part]} N·m",
                      "gold_line": f"| {part} | {vals[part]} N·m |"})

    # 列表类：编号步骤，问题问某一步的具体数值
    steps_pool = [
        "断开主电源并挂牌，等待 {n} 分钟待储能释放完毕",
        "拆下端盖固定螺栓共 {n} 颗，按对角顺序逐颗松开",
        "抽出旧滤芯，检查密封面划痕深度不超过 {n} 毫米",
        "装入新滤芯，密封圈涂抹润滑脂后压装到位",
        "按对角顺序紧固端盖螺栓至 {n} N·m",
        "空载试运行 {n} 分钟，记录振动与温度读数",
        "补加润滑油至油位窗中线以上 {n} 毫米处",
        "复测绝缘电阻，阻值应不低于 {n} MΩ",
    ]
    for i in range(12):
        did = f"LST-{i + 1:03d}"
        prod = rng.choice(PRODUCTS)
        steps = rng.sample(steps_pool, 6)
        nums = [rng.choice([5, 8, 10, 12, 15, 20, 30]) for _ in steps]
        lines = [f"{j + 1}. {s.format(n=nums[j])}" for j, s in enumerate(steps)]
        text = (f"# {prod} 滤芯更换作业步骤\n\n文档编号：{did}　版本：V1.0\n\n"
                f"## 作业步骤\n\n" + "\n".join(lines)
                + "\n\n## 完工确认\n\n作业完成后填写工单并由班组长签字确认，旧滤芯按危废流程处置。\n")
        (root / "corpus" / f"{did}.md").write_text(text, encoding="utf-8")
        j = rng.randrange(len(steps))
        evals.append({"qid": f"S{13 + i:03d}", "type": "list",
                      "q": f"{prod} 滤芯更换作业步骤的第{j + 1}步要求是什么？",
                      "gold": [did], "answer": steps[j].format(n=nums[j]),
                      "gold_line": lines[j]})

    # 条文类：规程条文，问题问某条的期限
    clause_pool = [
        "维护记录应保存 {n} 年，期满后经技术主管批准方可销毁",
        "外委维修应在故障确认后 {n} 小时内提交申请",
        "备件领用须提前 {n} 个工作日提交计划",
        "巡检发现异常应在 {n} 小时内上报区域技术支持",
        "年度保养计划应在每年一月的前 {n} 个工作日内发布",
        "培训考核不合格者应在 {n} 天内完成补考",
    ]
    for i in range(12):
        did = f"CLU-{i + 1:03d}"
        prod = rng.choice(PRODUCTS)
        clauses = rng.sample(clause_pool, 5)
        nums = [rng.choice([2, 3, 5, 7, 10, 15]) for _ in clauses]
        lines = [f"第{j + 1}条 {c.format(n=nums[j])}。" for j, c in enumerate(clauses)]
        text = (f"# {prod} 维护管理规程\n\n文档编号：{did}　版本：V2.0\n\n"
                f"## 规程条文\n\n" + "\n\n".join(lines)
                + "\n\n## 附则\n\n本规程由技术服务部负责解释，自发布之日起施行。\n")
        (root / "corpus" / f"{did}.md").write_text(text, encoding="utf-8")
        j = rng.randrange(len(clauses))
        evals.append({"qid": f"S{25 + i:03d}", "type": "clause",
                      "q": f"{prod} 维护管理规程第{j + 1}条的内容是什么？",
                      "gold": [did], "answer": clauses[j].format(n=nums[j]),
                      "gold_line": lines[j]})

    with open(root / "eval.jsonl", "w", encoding="utf-8") as fh:
        for e in evals:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"special corpus docs=36 eval={len(evals)}")


if __name__ == "__main__":
    main()
