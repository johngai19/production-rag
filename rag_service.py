"""兼容入口：原仓库的 rag_service.py 已重构为包 prag.service（store.py、app.py、reconcile.py）。

原命令 `uvicorn rag_service:app` 仍然可用，等价于 `uvicorn prag.service.app:app`。
"""

from prag.service.app import app  # noqa: F401
