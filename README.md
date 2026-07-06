# LangChain RAG Lab

LangChain 與 LLM 學習筆記系列的配套程式碼。
**完全跑在本地 Ollama，不需要任何 API Key。**

文章連結：
- [Ep-2：進階 RAG 技術](https://shouren-blog.lanya.dev/posts/langchain-與-llm-學習筆記-ep-2)
- [Ep-3：多模態 RAG 實作](https://shouren-blog.lanya.dev/posts/langchain-與-llm-學習筆記-ep-3)
- [Ep-4：用 RAGAS 評估 RAG](https://shouren-blog.lanya.dev/posts/langchain-與-llm-學習筆記-ep-4)

---

## 快速開始

### 1. 安裝環境

先確認已安裝 [uv](https://docs.astral.sh/uv/) 與 [Ollama](https://ollama.com/)。

```bash
git clone https://github.com/PeterChenTW/langchain-rag-lab.git
cd langchain-rag-lab
uv sync
```

### 2. 下載 Ollama 模型

```bash
ollama pull llama3.2-vision   # 圖片轉述（Ep-3）
ollama pull llama3.1          # 文字生成
ollama pull nomic-embed-text  # 嵌入向量
```

---

## 專案結構

```
langchain-rag-lab/
├── ep2_advanced_retrieval/       # Ep-2：進階檢索技術
│   ├── 01_semantic_chunking.py   #   語意分割
│   ├── 02_parent_document_retriever.py  # 父子文件
│   ├── 03_hybrid_search.py       #   BM25 + 向量混合檢索
│   ├── 04_multi_query.py         #   多重查詢改寫
│   └── 05_reranking.py           #   Cross-Encoder 重排序
│
├── ep3_multimodal_rag/           # Ep-3：多模態 RAG（主要實作）
│   ├── pipeline.py               #   ← 從這裡開始！完整管線
│   ├── pdf_parser.py             #   PDF 拆解（文字 + 圖片）
│   ├── caption.py                #   視覺模型圖片轉述
│   ├── build_index.py            #   建立 Chroma 向量索引
│   └── query.py                  #   查詢與生成回答
│
└── ep4_evaluation/               # Ep-4：RAGAS 評估
    ├── evaluate.py               #   評估 RAG 品質
    └── sample_dataset.json       #   範例評估資料集
```

---

## 各章節使用說明

### Ep-2：進階檢索技術

這些是獨立可執行的示範腳本，每個對應 Ep-2 文章的一個技術：

```bash
# 語意分割
uv run python ep2_advanced_retrieval/01_semantic_chunking.py

# 父子文件檢索（小 chunk 精準命中，大 chunk 完整回傳）
uv run python ep2_advanced_retrieval/02_parent_document_retriever.py

# 混合檢索（BM25 關鍵字 + 向量語意，RRF 合併）
uv run python ep2_advanced_retrieval/03_hybrid_search.py

# 多重查詢（LLM 自動改寫問題，提升 Recall）
uv run python ep2_advanced_retrieval/04_multi_query.py

# 重排序（Cross-Encoder，提升 Precision）
uv run python ep2_advanced_retrieval/05_reranking.py
```

### Ep-3：多模態 RAG（推薦從這裡動手）

用你自己的 PDF（最好含有圖表、表格）來試跑：

```bash
# 一次跑完整管線（建索引 + 問答）
uv run python ep3_multimodal_rag/pipeline.py \
  --pdf your_report.pdf \
  --question "第三季的營收如何？"

# 已有索引，只問答
uv run python ep3_multimodal_rag/pipeline.py \
  --question "有哪些成長趨勢？"

# 強制重建索引（換 PDF 時使用）
uv run python ep3_multimodal_rag/pipeline.py \
  --pdf new_report.pdf \
  --question "..." \
  --rebuild
```

> **注意**：第一次跑 `llama3.2-vision` 處理圖片較慢（約 10–30 秒/張），後續問答速度正常。
> 圖片多時建議把索引建好後保留，下次直接載入就好。

### Ep-4：評估 RAG 品質

先用 Ep-3 的 pipeline 跑出問答結果，再用這個腳本評估：

```bash
# 用範例資料集快速跑通流程
uv run python ep4_evaluation/evaluate.py

# 用你自己的資料（格式參考 sample_dataset.json）
uv run python ep4_evaluation/evaluate.py --dataset my_eval_data.json
```

輸出範例：
```
=== 評估結果 ===
  context_precision         : 0.891
  context_recall            : 0.923
  faithfulness              : 0.847
  answer_relevancy          : 0.912

=== 診斷建議 ===
  ✓ 各項指標均達標，系統品質良好！
```

---

## 指標速查

| 指標 | 它在量什麼 | 低分怎麼辦 |
|------|-----------|-----------|
| Context Precision | 撈回的有多少是有用的（雜訊比例） | 加重排序（Ep-2 05） |
| Context Recall | 應該找到的有沒有找到（漏撈） | 加混合檢索（Ep-2 03） |
| Faithfulness | 回答有沒有根據（幻覺） | 強化 prompt guardrail |
| Answer Relevancy | 回答有沒有切題 | 改善 prompt 設計 |

---

## 可選套件

```bash
# Ep-2 的 Cohere Reranking（需要 API Key）
uv add langchain-cohere

# Ep-2 的 Cross-Encoder 本地重排序（不需 API Key）
uv add sentence-transformers

# Ep-2 的 OpenAI SemanticChunker（需要 API Key）
uv add langchain-openai

# Ep-2 的 ColPali 文件影像檢索（需要 GPU）
uv add colpali-engine
```

---

## 常見問題

**Q：`llama3.2-vision` 跑很慢？**  
A：11B 模型第一次載入要時間。圖片多時，建議用 `build_index.py` 一次建完並保留 `chroma_db/`，之後直接用 `query.py` 問答就快了。

**Q：記憶體不夠？**  
A：可以先試 `llama3.2-vision:7b`（體積較小），或減少 PDF 頁數測試。

**Q：Chroma 索引在哪？**  
A：`./chroma_db/`，已在 `.gitignore` 中排除。換 PDF 時記得用 `--rebuild` 重建。
