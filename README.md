# production-rag

> English version: [README.en.md](README.en.md)

《生产级 RAG 与检索工程》配套代码。书中每一个数字都由本仓库的脚本生成，结果写在 `runs/` 下。

## 目录

```text
production-rag/
├── data/
│   ├── corpus/            贯穿语料 240 篇（manual/ procedure/ notice/，Markdown）
│   ├── special/           特殊版式语料（表格、列表、双栏，第 2 章）
│   ├── facts.jsonl        事实表（附录 B）
│   ├── eval.jsonl         日常评估集 120 条
│   ├── holdout.jsonl      保留集 40 条
│   ├── corpus_spec.json   语料规格（型号、事项、故障码、版本）
│   └── access_policy.json 访问策略（第 16 章）
├── src/prag/              Python 包
│   ├── corpus/            语料生成、加载、扩展语料、长文档
│   ├── evalset/           事实表、评估集派生与自检
│   ├── parsing/           PDF 文本层、Docling、OCR、Office、版式与元数据（第 2 章）
│   ├── chunking/          切分策略与块记录（第 3 章）
│   ├── embedding/         bge-m3 稠密与稀疏、sentence-transformers 封装、嵌入检查（第 4 章）
│   ├── stores/            精确检索、Chroma、Qdrant、pgvector、LanceDB、金丝雀查询（第 5 章）
│   ├── retrieval/         BM25 与分词、稠密索引、融合、句子窗口合并（第 6、13 章）
│   ├── query/             规则与模型抽取、校验、路由、会话条件、改写、扩展、HyDE、分解（第 7 章）
│   ├── rerank/            交叉编码器重排与分数混合（第 8 章）
│   ├── generation/        引用校验、派生值、拒答、结构化答案、冲突处置（第 9 章）
│   ├── assembly/          排序、合并、去重、保底、截断、压缩（第 10 章）
│   ├── metrics/           检索指标与统计（第 11 章）
│   ├── judge/             模型裁判与抽检样本量（第 12 章）
│   ├── service/           检索服务：版本存储、嵌入缓存、增量与对账（第 14 章）
│   ├── security/          入库扫描、权限过滤、多租户可见范围、缓存键（第 16、18 章）
│   ├── case/              案例一的管线配置与变更范围判定（第 17 章）
│   └── llm.py             OpenAI 兼容接口的生成模型封装
├── scripts/               各章的实验脚本（见下表）
├── tests/                 单元测试（pytest）
└── tools/run_snippets.py  执行书稿中的代码块并比对输出
```

## 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[parsing,stores,dev]"
python scripts/gen_corpus.py      # 语料指纹应为 e714189dd6f3dd75
python scripts/gen_eval.py
pytest -q
```

Python 3.12。依赖与模型的版本见书中附录 A。第 12 章的 RAGAS 与 DeepEval 装在单独的虚拟环境中：

```bash
python -m venv .venv-evaltools && .venv-evaltools/bin/pip install "ragas>=0.4.4" "deepeval>=4.3.7" langchain-openai
```

## 生成模型

生成模型通过 OpenAI 兼容接口调用，由环境变量配置：

```bash
export PRAG_LLM_BASE_URL=http://localhost:11434/v1   # 本地 Ollama
export PRAG_LLM_MODEL=lfm3:1.7b
export PRAG_LLM_API_KEY=ollama
export PRAG_LLM_REASONING=none                       # 关闭思考输出；非思考模型置空
```

生成结果缓存在 `runs/llm_cache.json`，键是完整的提示文本（含系统提示）；换模型时换一个缓存文件。

## 容器（第 5、6 章）

```bash
docker run -d --name prag-qdrant -p 127.0.0.1:16333:6333 -p 127.0.0.1:16334:6334 qdrant/qdrant:v1.21.0
docker run -d --name prag-pg -p 127.0.0.1:15432:5432 -e POSTGRES_PASSWORD=prag -e POSTGRES_DB=prag pgvector/pgvector:pg17
docker run -d --name prag-es -p 127.0.0.1:19200:9200 -e discovery.type=single-node \
  -e xpack.security.enabled=false -e "ES_JAVA_OPTS=-Xms512m -Xmx512m" elasticsearch:9.6.0
docker exec prag-es bin/elasticsearch-plugin install --batch analysis-smartcn && docker restart prag-es
```

## 各章脚本

| 章 | 脚本 | 结果 |
|---|---|---|
| 1、2 | gen_corpus.py、gen_eval.py、parse_compare.py、convert_compare.py | parse_compare.json |
| 3 | eval_chunking.py、fact_span_coverage.py、token_lengths.py | chunking.json |
| 4 | eval_models.py、eval_qwen3_embedding.py、qwen3_version_check.py、normalization_demo.py、embedding_probe.py | models.json、qwen3_embedding.json |
| 5 | encode_expanded.py、eval_stores.py、canary_demo.py、eval_filter_latency.py、pg_plan_check.py | stores.json、filter_latency.json、pg_plan_check.json |
| 6 | eval_hybrid.py、es_bm25.py | hybrid.json、es_bm25.json |
| 7 | eval_query.py、latency_query.py | query.json、latency_query.json |
| 8 | eval_rerank.py、rerank_analysis.py | rerank.json、rerank_analysis.json |
| 9 | eval_generation.py、eval_generation_extra.py | generation.json、generation_extra.json |
| 10 | assembly_offline.py、eval_assembly.py、eval_voice.py、eval_compress_boundary.py | assembly_offline.json、assembly.json、voice.json、compress_boundary.json |
| 11 | eval_stats.py | stats.json |
| 12 | eval_judge.py、eval_tools.py | judge.json、tools.json |
| 13 | eval_structures.py、gen_index.py | structures.json、gen_index.json |
| 14 | run_service_test.py | service_test.json |
| 15 | eval_perf.py、latency_prefill.py | perf.json、latency_prefill.json |
| 16 | security_offline.py、eval_injection.py、eval_acl_granularity.py | security_offline.json、injection.json、acl_granularity.json |
| 17 | run_case.py（--no-generation 只跑检索） | case_retrieval.json、case.json |
| 18 | eval_scale_tenant.py、scale_example.py、eval_version_crosstalk.py、eval_acl_propagation.py、eval_drift_walk.py、eval_longdoc_default.py | scale_tenant.json、version_crosstalk.json、acl_propagation.json、drift_walk.json、longdoc_default.json |

## 检索服务（第 14 章）

```bash
RAG_STORE=/srv/rag_store RAG_MODEL=BAAI/bge-m3 uvicorn prag.service.app:app --port 8414 --workers 1
```

必须单进程运行。接口文档在 `/apidocs`，`/docs` 是对账用的文档清单端点。

## 书稿代码的校验

```bash
python tools/run_snippets.py <书稿章节.md> . <输出记录.md>
```

按顺序执行一章中的全部 Python 代码块，把输出与紧随其后的输出块逐字比较，并核对标注「摘自」的代码块与仓库文件逐行一致。
