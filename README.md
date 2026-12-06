# production-rag

《生产级 RAG 与检索工程》配套源码。

- `gen_corpus.py` 生成贯穿语料（240 篇，固定种子，见第 1、2 章）
- `gen_eval.py` 由事实表派生 120 条评估集（见第 11 章、附录 B）
- `render_pdf.py` / `parse_compare.py` 文档解析对照（第 2 章）
- `eval_retrieval.py` 切分与检索策略对照评估（第 3、5、6、11 章）
- `rerank_eval.py` 重排对照评估，含上下文前置开关（第 8 章）
- `runs/` 各次评估的原始结果

环境变量：云端对照实验的 API 钥经 `OPENROUTER_API_KEY` 注入，代码内不含任何凭据。
