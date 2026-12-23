"""对账：以源头文档清单为准，把索引修正到一致。

顺序是先新增与修改、最后删除：先删后加，正在被问到的文档会短暂消失；先加后删，只多占一轮存储。
client 是任何带 get/post/put/delete 方法、返回带 json() 与 status_code 的响应对象的 HTTP 客户端
（httpx.Client、FastAPI 的 TestClient 都可以）。
"""

from __future__ import annotations

from .store import content_hash


def reconcile(source_docs: dict[str, str], client, hash_len: int = 12) -> dict:
    indexed = client.get("/docs").json()["docs"]
    added = modified = deleted = 0
    for doc_id, text in source_docs.items():
        if doc_id not in indexed:
            client.post(f"/docs/{doc_id}", json={"text": text})
            added += 1
        elif indexed[doc_id] != content_hash(text)[:hash_len]:
            client.put(f"/docs/{doc_id}", json={"text": text})
            modified += 1
    for doc_id in indexed:
        if doc_id not in source_docs:
            client.delete(f"/docs/{doc_id}")
            deleted += 1
    return {"added": added, "modified": modified, "deleted": deleted}
