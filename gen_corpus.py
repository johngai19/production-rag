#!/usr/bin/env python3
"""生成《生产级 RAG 与检索工程》的贯穿语料与事实表。

语料为一家虚构设备厂商「衡岳重工」的运维知识库：产品手册、故障处理规程、
服务通告三类，共 240 篇。全部内容由固定随机种子程序化生成，事实先落入
facts.jsonl，文档正文由事实渲染，评估集再由同一张事实表派生，保证读者在
本地生成的语料与书中一致、评估的金标答案与正文逐字对应。

用法：python gen_corpus.py --out corpus/
"""
import argparse
import json
import random
from pathlib import Path

PRODUCTS = [
    ("HY-K", "空压机", ["HY-K55", "HY-K75", "HY-K110"]),
    ("HY-B", "工业泵", ["HY-B200", "HY-B350", "HY-B500"]),
    ("HY-D", "驱动电机", ["HY-D90", "HY-D132", "HY-D200"]),
]

FAULTS = [
    ("E{line}01", "排气温度过高", "冷却风道积尘或冷却液液位低于下限", "停机冷却后清理风道，补液至上下限之间，复测温度"),
    ("E{line}02", "启动电流超限", "电源电压低于额定值 10% 或绕组绝缘下降", "测量三相电压与绝缘电阻，绝缘低于 1 MΩ 时送修"),
    ("E{line}03", "振动值超限", "地脚螺栓松动或联轴器对中偏差超过 0.1 mm", "按对角顺序复紧地脚螺栓，重新对中至 0.05 mm 以内"),
    ("E{line}04", "油压低于下限", "油路过滤器堵塞或油泵磨损", "更换过滤器后复测，仍低于下限时拆检油泵"),
    ("E{line}05", "通讯中断", "总线终端电阻缺失或线缆屏蔽层接地不良", "检查终端电阻为 120 Ω，屏蔽层单端接地"),
    ("E{line}06", "压力建立缓慢", "进气阀开度不足或管路泄漏", "肥皂水检漏，修复后做保压测试"),
    ("E{line}07", "异常噪声", "轴承游隙超标或异物进入流道", "停机盘车确认异响位置，更换轴承或清理流道"),
    ("E{line}08", "频繁启停", "压力带设置过窄或储气罐容积不足", "将压力带放宽至 0.15 MPa 以上，核算储气罐容积"),
]

MAINT = [
    ("润滑油更换", [2000, 4000, 6000], "小时"),
    ("油气分离滤芯更换", [3000, 6000, 8000], "小时"),
    ("空气滤芯清洁", [500, 1000, 1500], "小时"),
    ("冷却液更换", [12, 24, 36], "个月"),
    ("皮带张紧检查", [1000, 2000, 3000], "小时"),
    ("绝缘电阻复测", [6, 12, 18], "个月"),
]

TORQUES = [("地脚螺栓", [85, 120, 210]), ("端盖螺栓", [25, 40, 65]), ("联轴器螺栓", [45, 70, 110]), ("法兰螺栓", [60, 95, 150])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="corpus")
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "manual").mkdir(parents=True, exist_ok=True)
    (out / "procedure").mkdir(parents=True, exist_ok=True)
    (out / "notice").mkdir(parents=True, exist_ok=True)

    facts: list[dict] = []
    seq = {"manual": 0, "procedure": 0, "notice": 0}

    def emit(kind: str, title: str, body: str, meta: dict, fact_rows: list[dict]) -> None:
        seq[kind] += 1
        doc_id = f"{kind[:3].upper()}-{seq[kind]:03d}"
        version = meta.pop("version")
        eff = meta.pop("effective")
        header = (
            f"# {title}\n\n"
            f"文档编号：{doc_id}　版本：{version}　生效日期：{eff}　发布单位：衡岳重工技术服务部\n\n"
        )
        (out / kind / f"{doc_id}.md").write_text(header + body, encoding="utf-8")
        for row in fact_rows:
            row["doc_id"] = doc_id
            facts.append(row)

    # ---- 产品手册：每型号 2 个版本 x 3 条线 x 3 型号 x 若干篇 = 72 篇 ----
    for line, pname, models in PRODUCTS:
        for mi, model in enumerate(models):
            for ver, eff in (("V2.1", "2025-03-01"), ("V3.0", "2026-01-15")):
                for part, (item_name, values, unit) in enumerate(MAINT):
                    val = values[mi]
                    emit(
                        "manual",
                        f"{model} {pname}维护手册 第{part + 1}节 {item_name}",
                        (
                            f"## 适用范围\n\n本节适用于 {model} {pname}的{item_name}作业。"
                            f"作业人员须持有衡岳重工认证的上岗证，并在作业前完成停机挂牌。\n\n"
                            f"## 周期与标准\n\n{item_name}的周期为每 {val} {unit} 一次。"
                            f"新机型在磨合期（首 {val // 2} {unit}）结束后须提前完成首次{item_name}，此后按标准周期执行。"
                            f"若设备运行环境粉尘浓度高于 0.5 mg/m³，周期缩短为标准值的三分之二。\n\n"
                            f"## 作业要点\n\n作业完成后填写维护记录单，记录单号与本手册编号一并归档。"
                            f"更换下来的旧件按危废流程处置，不得与一般固废混放。发现周期内重复出现同一异常时，"
                            f"转入故障处理规程排查，不在本节处理范围内。\n"
                        ),
                        {"version": ver, "effective": eff, "product": model},
                        [{"kind": "maint", "product": model, "item": item_name, "value": val, "unit": unit,
                          "version": ver, "section": f"第{part + 1}节"}],
                    )

    # ---- 故障处理规程：3 条线 x 8 故障 x 4 篇变体 = 96 篇 ----
    for line, pname, models in PRODUCTS:
        for code_t, fname, cause, fix in FAULTS:
            code = code_t.format(line=line[-1])
            for vi, model in enumerate(models + [models[0]]):
                emit(
                    "procedure",
                    f"故障 {code} 处理规程（{model}）",
                    (
                        f"## 现象\n\n{model} {pname}运行中报故障码 {code}，对应故障为「{fname}」，设备自动停机并锁定启动。\n\n"
                        f"## 原因判定\n\n该故障的常见原因是{cause}。判定顺序为先外后内：先核对运行环境与外部条件，"
                        f"再拆检内部部件。每完成一步判定记录一次读数，读数写入维修工单。\n\n"
                        f"## 处理步骤\n\n{fix}。处理完成后空载试运行 10 分钟，复测关键读数在正常范围内方可交付。"
                        f"若同一故障码在 72 小时内重复出现，升级至区域技术支持并附全部读数记录。\n\n"
                        f"## 安全事项\n\n拆检前确认主电源断开且储能部件泄压完毕。{pname}内部残余压力未释放时禁止开启端盖。\n"
                    ),
                    {"version": "V1.4" if vi < 3 else "V1.5", "effective": "2025-06-01" if vi < 3 else "2025-11-20",
                     "product": model},
                    [{"kind": "fault", "product": model, "code": code, "name": fname, "cause": cause, "fix": fix}],
                )

    # ---- 服务通告：紧固扭矩与参数变更等 72 篇 ----
    notice_topics = []
    for line, pname, models in PRODUCTS:
        for part_name, values in TORQUES:
            for mi, model in enumerate(models):
                notice_topics.append((model, pname, part_name, values[mi]))
    for i, (model, pname, part_name, torque) in enumerate(notice_topics):
        year = 2025 + (i % 2)
        month = 1 + (i % 12)
        emit(
            "notice",
            f"关于 {model} {part_name}紧固扭矩的服务通告",
            (
                f"## 背景\n\n售后跟踪发现，部分 {model} {pname}在运行满一年后出现{part_name}松动个案，"
                f"原因为装配扭矩沿用旧标准。本通告统一该部位的紧固要求。\n\n"
                f"## 新要求\n\n{model} 的{part_name}紧固扭矩调整为 {torque} N·m，按对角顺序分两次拧紧，"
                f"第二次拧紧前间隔不少于 10 分钟。原手册中低于此值的记载同时作废。\n\n"
                f"## 执行范围\n\n本通告发布后出厂的设备按新要求装配；在用设备在下一次计划维护时按新要求复紧。\n"
            ),
            {"version": "V1.0", "effective": f"{year}-{month:02d}-01", "product": model},
            [{"kind": "torque", "product": model, "part": part_name, "value": torque, "unit": "N·m"}],
        )

    facts_path = out / "facts.jsonl"
    with facts_path.open("w", encoding="utf-8") as f:
        for row in facts:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    total = sum(seq.values())
    print(f"docs={total} facts={len(facts)} by_kind={seq}")


if __name__ == "__main__":
    main()
