"""贯穿语料的加载与元数据解析。

每篇文档的文首三行固定为：一级标题、空行、元数据行（编号、版本、
生效日期、发布单位）。加载器把它们解析成 Document 的字段，并按文档
类型补出型号、产品线与版本替代关系，供切分、过滤与评估共同使用。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_META = re.compile(
    r"^文档编号：(?P<doc_id>\S+)　版本：(?P<version>\S+)　生效日期：(?P<effective>\d{4}-\d{2}-\d{2})"
    r"(?:　发布单位：(?P<publisher>\S+))?$"
)
_MODEL = re.compile(r"HY-[A-Z]\d+")
_TYPE_BY_PREFIX = {"MAN": "manual", "PRO": "procedure", "NOT": "notice"}
_LINE_BY_LETTER = {"K": "空压机", "B": "工业泵", "D": "驱动电机"}


@dataclass
class Document:
    """一篇已解析的文档。text 为原文全文，sections 为（节标题, 节正文）列表。"""

    doc_id: str
    doc_type: str
    title: str
    version: str
    effective: str
    publisher: str
    model: str
    product_line: str
    text: str
    sections: list[tuple[str, str]] = field(default_factory=list)
    supersedes: str | None = None
    superseded_by: str | None = None
    path: str | None = None

    @property
    def body(self) -> str:
        """去掉文首标题与元数据行之后的正文。"""
        return "\n\n".join(f"## {h}\n\n{t}" for h, t in self.sections)

    def metadata(self) -> dict:
        """写入索引载荷的元数据字段。"""
        return {
            "doc_id": self.doc_id,
            "doc_type": self.doc_type,
            "title": self.title,
            "version": self.version,
            "effective": self.effective,
            "publisher": self.publisher,
            "model": self.model,
            "product_line": self.product_line,
            "supersedes": self.supersedes,
            "superseded_by": self.superseded_by,
        }


def parse_document(text: str, path: str | None = None) -> Document:
    """解析单篇文档文本。文首格式不符时抛出 ValueError，入库环节据此拦截。"""
    lines = text.split("\n")
    if len(lines) < 3 or not lines[0].startswith("# "):
        raise ValueError(f"缺少一级标题：{path}")
    meta = _META.match(lines[2].strip())
    if meta is None:
        raise ValueError(f"元数据行格式不符：{path}: {lines[2]!r}")
    title = lines[0][2:].strip()
    models = _MODEL.findall(title)
    if not models:
        raise ValueError(f"标题中没有型号：{path}")
    model = models[0]
    sections: list[tuple[str, str]] = []
    current, buf = None, []
    for line in lines[3:]:
        if line.startswith("## "):
            if current is not None:
                sections.append((current, "\n".join(buf).strip()))
            current, buf = line[3:].strip(), []
        else:
            buf.append(line)
    if current is not None:
        sections.append((current, "\n".join(buf).strip()))
    doc_id = meta["doc_id"]
    return Document(
        doc_id=doc_id,
        doc_type=_TYPE_BY_PREFIX.get(doc_id.split("-")[0], "other"),
        title=title,
        version=meta["version"],
        effective=meta["effective"],
        publisher=meta["publisher"] or "",
        model=model,
        product_line=_LINE_BY_LETTER[model[3]],
        text=text,
        sections=sections,
        path=path,
    )


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in version.lstrip("Vv").split("."))


def _family_key(doc: Document) -> tuple:
    """同一「事项」的不同版本属于同一族：手册按型号＋节标题，规程按型号＋故障码，通告按型号＋部位。"""
    if doc.doc_type == "manual":
        return ("manual", doc.model, doc.title.split("维护手册")[-1].strip())
    if doc.doc_type == "procedure":
        return ("procedure", doc.model, doc.title.split()[1])
    return (doc.doc_type, doc.model, doc.title)


def link_versions(docs: list[Document]) -> None:
    """在同族文档之间补出 supersedes / superseded_by 关系（按版本号排序，新版替代旧版）。"""
    families: dict[tuple, list[Document]] = {}
    for doc in docs:
        families.setdefault(_family_key(doc), []).append(doc)
    for members in families.values():
        members.sort(key=lambda d: _version_key(d.version))
        for older, newer in zip(members, members[1:]):
            newer.supersedes = older.doc_id
            older.superseded_by = newer.doc_id


def load_corpus(root: str | Path) -> list[Document]:
    """加载 root 下全部 .md 文档（按编号排序），并补出版本替代关系。"""
    paths = sorted(Path(root).rglob("*.md"), key=lambda p: p.stem)
    docs = [parse_document(p.read_text(encoding="utf-8"), str(p)) for p in paths]
    link_versions(docs)
    return docs
