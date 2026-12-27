"""结构化查询的受控执行：模型只选择查询模板与参数，SQL 文本由代码持有。"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class QueryTemplate:
    sql: str                                  # 只含命名占位符，不拼接字符串
    params: Mapping[str, str]                 # 参数名 -> 正则，整串匹配
    describe: str


TEMPLATES = {
    "stock_by_model": QueryTemplate(
        "SELECT warehouse, qty, updated_at FROM stock WHERE model = :model ORDER BY warehouse",
        {"model": r"HY-[A-Z]\d{2,3}"}, "某型号的库存"),
    "last_maintenance": QueryTemplate(
        "SELECT order_no, done_at FROM maintenance WHERE model = :model AND item = :item ORDER BY done_at DESC LIMIT 1",
        {"model": r"HY-[A-Z]\d{2,3}", "item": r"[一-鿿]{2,12}"}, "某型号某事项的最近一次维护"),
}


class LookupError_(ValueError):
    pass


def run_lookup(conn: sqlite3.Connection, name: str, args: Mapping[str, str], max_rows: int = 50) -> dict:
    """返回列名、行与所用模板。模板名或参数不合法时抛错，不做任何猜测。"""
    tpl = TEMPLATES.get(name)
    if tpl is None:
        raise LookupError_(f"未登记的查询：{name}")
    if set(args) != set(tpl.params):
        raise LookupError_(f"参数应为 {sorted(tpl.params)}，得到 {sorted(args)}")
    for k, pattern in tpl.params.items():
        if not re.fullmatch(pattern, str(args[k])):
            raise LookupError_(f"参数 {k} 的取值不合法：{args[k]!r}")
    cur = conn.execute(tpl.sql, dict(args))
    rows = cur.fetchmany(max_rows + 1)
    return {"columns": [c[0] for c in cur.description], "rows": rows[:max_rows], "truncated": len(rows) > max_rows,
            "source": f"{name}({', '.join(f'{k}={v}' for k, v in args.items())})"}
