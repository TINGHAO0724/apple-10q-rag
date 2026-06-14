# Apple 10-Q Multi-Modal RAG System

## 项目目标

构建一个基于 Apple Inc. SEC 10-Q 季报的多模态检索增强生成（RAG）系统，支持：

- 从 PDF 中提取文本、表格、图片
- 将内容切片、向量化并存入向量数据库
- 对用户提问进行混合检索（关键词 + 语义）+ 神经网络重排序
- 基于检索结果由本地 LLM 生成带引用的回答

---

## 数据源

- **来源**：美国 SEC EDGAR 公开数据库（https://www.sec.gov/）
- **内容**：Apple Inc.（CIK 0000320193）全部 10-Q 季报
- **时间范围**：1994-01-26 ~ 2026-05-01（共 97 份 PDF）
- **存储位置**：`AAPL_10Q/`
- **提取产物**：`extracted/<pdf_stem>/images/`（图片）、`extracted/<pdf_stem>/tables/`（Markdown 表格）

---

## 系统架构

```
AAPL_10Q/ (97 PDFs)
      │
      ▼
┌─────────────────────────────────────┐
│  Stage 1: Ingest  (pipeline/ingest) │  pymupdf + pdfplumber
│  文本 / 表格 / 图片提取              │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 2: Chunk  (pipeline/chunk)   │  ~2000字符，200字符重叠
│  文本切片 / 表格1chunk / 图片1chunk  │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 3: Embed  (pipeline/embed)   │  all-MiniLM-L6-v2 (384维)
│  向量化                              │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 4: Index  (pipeline/index)   │  Elasticsearch 9.4.2
│  BM25文本字段 + dense_vector字段     │
└──────────────┬──────────────────────┘
               │
      ┌────────┘  (用户提问)
      ▼
┌─────────────────────────────────────┐
│  Stage 5: Retrieve (pipeline/retr.) │  BM25 + kNN + RRF混合检索
│  混合检索 top-20候选                 │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 6: Rerank  (pipeline/rerank) │  cross-encoder/ms-marco-MiniLM-L-6-v2
│  神经网络重排序 → top-5              │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 7: Answer  (pipeline/answer) │  Ollama hermes3:8b（本地）
│  生成带[N]引用的回答                 │
└─────────────────────────────────────┘
               │
               ▼
        Streamlit UI (app.py)
        http://localhost:8501
```

---

## RAG 流程详解

| 步骤 | 技术 | 说明 |
|------|------|------|
| 文档读取 | `pymupdf` (fitz) | 逐页提取文本和嵌入图片 |
| 表格提取 | `pdfplumber` | 结构化表格转 Markdown |
| 文本切片 | 自定义分段器 | 按段落分割，~2000字符，200字符重叠 |
| 向量化 | `sentence-transformers` | `all-MiniLM-L6-v2`，384维，cosine相似度 |
| 索引存储 | `Elasticsearch 9.4.2` | BM25 倒排索引 + kNN dense_vector 索引 |
| 混合检索 | ES Retriever API | BM25 + kNN 双路召回，RRF 融合排序 |
| 重排序 | CrossEncoder | `ms-marco-MiniLM-L-6-v2` 对 (query, passage) 打分 |
| 答案生成 | Ollama | `hermes3:8b` 本地运行，无需 API Key |
| 前端界面 | Streamlit | 实时问答，侧边栏过滤（日期/内容类型） |

---

## 使用的模型 / 工具 / 向量库

| 类别 | 具体工具 |
|------|---------|
| PDF解析 | `pymupdf 1.27`、`pdfplumber 0.11` |
| 向量化模型 | `all-MiniLM-L6-v2`（384维，sentence-transformers） |
| 重排序模型 | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| 向量数据库 | `Elasticsearch 9.4.2`（Docker，本地部署） |
| 答案生成LLM | `hermes3:8b`（Ollama，本地运行） |
| 检索策略 | Hybrid Search（BM25 + kNN）+ RRF + Neural Rerank |
| 前端 | `Streamlit 1.58` |
| Python 环境 | `conda py314`，Python 3.14.4 |

---

## 测试问题与回答结果

### Q1: What was Apple's gross margin percentage in fiscal Q1 2024?

**Answer:**
> The gross margin percentage for Apple in the first quarter of 2024 was **45.9%**. This can be found on page 19 of the 10-Q filing from February 2, 2024 (`10Q_2024-02-02_...pdf`). [1]

**Sources:** `10Q_2024-02-02_0000320193-24-000006.pdf` p.19 | filed 2024-02-02

---

### Q2: What are the main risk factors Apple mentioned related to supply chain?

**Answer:**
> The main risk factors Apple mentioned related to supply chain include global supply chains being highly concentrated, which could result in significant disruptions due to geopolitical tensions or conflict. These events can make it difficult or impossible for the Company to manufacture and deliver products, create delays and inefficiencies in the supply and manufacturing chain, result in slowdowns to service offerings, increase costs, and negatively impact consumer demand. [1][4]

**Sources:** `10Q_2025-05-02_...pdf` p.23 | `10Q_2022-04-29_...pdf` p.23 | `10Q_2023-02-03_...pdf` p.21

---

### Q3: How did iPhone revenue change year over year in 2022?

**Answer:**
> iPhone revenue represented a moderately higher proportion of net sales year over year in 2022. [1][2]

**Sources:** `10Q_2022-04-29_...pdf` p.10 | `10Q_2022-07-29_...pdf` p.10

---

## 当前系统不足与可优化方向

### 不足

| 问题 | 描述 |
|------|------|
| **无时间感知** | 提问"最新"或"latest"时，系统无法识别时间意图，可能返回旧报告而非 2026 年最新数据。原因：embedding 模型将"latest"视为普通词，不触发日期过滤 |
| **早期 PDF 质量差** | 1994–2000 年的 PDF 由 HTML 转换而来，包含 SEC 网站导航栏等噪音内容，影响检索质量 |
| **图片未语义化** | 图片 chunk 仅有占位符文本，未生成 caption（需 Anthropic API Key），无法通过语义检索图表 |
| **无对话记忆** | 每次问答独立，不支持追问（如"那 2022 年呢？"） |
| **答案质量有限** | `hermes3:8b` 是本地小模型，复杂财务分析能力有限，有时回答过于保守或不够精确 |
| **无 query 理解** | 复杂问题不会被拆解，如"比较 2020 和 2023 的营收"只会作为单一查询处理 |

### 可优化方向

| 方向 | 方案 |
|------|------|
| **时间感知检索** | 在 query 前加一步意图识别，提取时间词（"latest"→最新日期，"2023"→日期范围过滤），自动注入 `filing_date_from/to` 参数 |
| **Query 改写/分解** | 将复杂问题拆解为多个子查询（Query Decomposition），分别检索后合并（RAG Fusion） |
| **图片 Caption** | 接入 Claude Haiku / GPT-4o Vision 对图表生成语义描述，支持"Apple 营收趋势图"类查询 |
| **对话历史** | 引入 session 记忆，将上下文拼入 prompt，支持多轮追问 |
| **更强 LLM** | 用 `claude-opus-4-8` 或 `gemma4`（已在 Ollama 中）替换 hermes3，提升回答质量 |
| **数据清洗** | 对早期 PDF 过滤 SEC 网站 boilerplate，或直接跳过 2000 年以前的文件 |
