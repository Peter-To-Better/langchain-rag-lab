# LangChain RAG Lab

LangChain 與 LLM 學習筆記系列的配套程式碼。
**完全跑在本地 Ollama，不需要任何 API Key。**

文章連結：
- [Ep-1：RAG 入門教學（LangChain + Ollama）](https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-1)
- [Ep-2：進階 RAG 技術](https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2)
- [Ep-3：多模態 RAG 實作](https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-3)
- [Ep-4：用 RAGAS 評估 RAG](https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-4)

---

## 快速開始

### 1. 安裝環境

先確認已安裝 [uv](https://docs.astral.sh/uv/) 與 [Ollama](https://ollama.com/)。

```bash
git clone https://github.com/Peter-To-Better/langchain-rag-lab.git
cd langchain-rag-lab
uv sync
```

### 2. 下載 Ollama 模型

```bash
ollama pull qwen2.5vl:7b      # 圖片轉述（Ep-3）
ollama pull llama3.1          # 文字生成
ollama pull nomic-embed-text  # 嵌入向量
```

---

## 專案結構

```
langchain-rag-lab/
├── ep1_basic_rag/
│   └── rag.py                    # Ep-1：最陽春的 RAG（載入→分割→嵌入→索引→檢索→生成）
│
├── ep2_advanced_retrieval/       # Ep-2：進階檢索技術，全部用同一份勞動基準法當語料
│   ├── _labor_law.py             #   共用語料：勞基法全文（98 條，來源全國法規資料庫）
│   ├── _labor_law_chapters.py    #   條號 -> 章節對照（06 上下文檢索用）
│   ├── 00_baseline_vs_advanced.py #  Ep-1 baseline vs Ep-2 進階管線，同題對照
│   ├── 01_semantic_chunking.py   #   語意分割 vs 固定字數切割
│   ├── 02_parent_document_retriever.py  # 父子文件檢索
│   ├── 03_hybrid_search.py       #   BM25 + 向量混合檢索，RRF 合併
│   ├── 04_multi_query.py         #   多重查詢改寫
│   ├── 05_reranking.py           #   Cross-Encoder 重排序
│   ├── 06_contextual_retrieval.py #  上下文檢索（Anthropic contextual retrieval）
│   └── 07_full_pipeline.py       #   完整管線：查詢改寫+混合檢索+重排序，可切換 --baseline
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

### Ep-1：基礎 RAG

```bash
# 下載示範文件（財政部綜合所得稅結算申報書說明）
curl -L "https://download.tax.nat.gov.tw/irx/doc/114%E5%B9%B4%E5%BA%A6%E7%B6%9C%E5%90%88%E6%89%80%E5%BE%97%E7%A8%85%E7%B5%90%E7%AE%97%E7%94%B3%E5%A0%B1%E6%9B%B8%E8%AA%AA%E6%98%8E.pdf" -o tax-guide.pdf

uv run python ep1_basic_rag/rag.py --pdf tax-guide.pdf --question "撫養父母的免稅額條件是什麼？"
```

### Ep-2：進階檢索技術

01-06 是獨立可執行的示範腳本，每個對應文章的一個技術；00 跟 07 是把整條管線串起來對照用的：

```bash
# Ep-1 baseline vs Ep-2 進階管線，同一題直接看差異
uv run python ep2_advanced_retrieval/00_baseline_vs_advanced.py --question "雇主什麼時候可以不發資遣費？"

# 語意分割 vs 固定字數切割
uv run python ep2_advanced_retrieval/01_semantic_chunking.py

# 父子文件檢索（小 chunk 精準命中，大 chunk 完整回傳）
uv run python ep2_advanced_retrieval/02_parent_document_retriever.py

# 混合檢索（BM25 關鍵字 + 向量語意，RRF 合併）
uv run python ep2_advanced_retrieval/03_hybrid_search.py

# 多重查詢（LLM 自動改寫問題，提升 Recall）
uv run python ep2_advanced_retrieval/04_multi_query.py

# 重排序（Cross-Encoder，提升 Precision）
uv run python ep2_advanced_retrieval/05_reranking.py

# 上下文檢索（每個 chunk 嵌入前先讓 LLM 生成上下文說明，98 條全跑要幾分鐘）
uv run python ep2_advanced_retrieval/06_contextual_retrieval.py

# 完整管線：查詢改寫 + 混合檢索 + 重排序
uv run python ep2_advanced_retrieval/07_full_pipeline.py --question "雇主什麼時候可以不發資遣費？"
# 加 --baseline 退回 Ep-1 純向量 top-4，方便對照
uv run python ep2_advanced_retrieval/07_full_pipeline.py --question "..." --baseline
```

> 這幾支腳本用同一份 `_labor_law.py`（勞動基準法全文）當語料，方便你比較不同技術在同一份文件上的效果差異。實際跑出來的條號、分數會因為模型版本、embedding 非完全確定性而跟文章截圖有些微出入，是正常現象，不是腳本壞了。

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

> **注意**：第一次跑 `qwen2.5vl:7b` 處理圖片較慢（約 10–30 秒/張），後續問答速度正常。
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
=== 評估結果（各指標平均）===
  context_precision        : 1.000
  context_recall            : 0.611
  faithfulness              : 0.600
  answer_relevancy          : 0.467

=== 診斷建議 ===
  ⚠ Context Recall 偏低 → 檢索漏掉關鍵資料
    ...
```

> 分數會因為本地小模型（llama3.1）當裁判的誤差而有波動，這正是文章提醒過的：本地裁判適合拿來「比較不同版本的相對好壞」，不是拿來對絕對分數。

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

`jieba`（中文斷詞，Ep-2 BM25 要用）、`sentence-transformers`（Cross-Encoder 重排序，Ep-2/Ep-3 要用）已經是必要依賴，`uv sync` 就會裝好。下面這些才是真正可選的：

```bash
# Ep-2 的 Cohere Reranking（需要 API Key，取代本地 sentence-transformers）
uv add langchain-cohere

# Ep-2 的 OpenAI SemanticChunker（需要 API Key，取代本地 Ollama embedding）
uv add langchain-openai

# Ep-2 的 ColPali 文件影像檢索（需要 GPU）
uv add colpali-engine
```

---

## 常見問題

**Q：`qwen2.5vl:7b` 跑很慢？**
A：模型第一次載入要時間。圖片多時，建議用 `build_index.py` 一次建完並保留 `chroma_db/`，之後直接用 `query.py` 問答就快了。

**Q：記憶體不夠？**
A：可以先試 `qwen2.5vl:3b`（體積較小），或減少 PDF 頁數測試。

**Q：為什麼不用 `llama3.2-vision`？**
A：Ollama 新版引擎（v0.30.0+）已不支援它用的 `mllama` 架構，目前會直接載入失敗（[ollama/ollama#16547](https://github.com/ollama/ollama/issues/16547)），這系列改用 `qwen2.5vl:7b`。

**Q：Chroma 索引在哪？**
A：`./chroma_db/`（Ep-3）或 `./chroma_db_ep1/`（Ep-1），已在 `.gitignore` 中排除。換 PDF 時記得用 `--rebuild` 重建。

**Q：`uv run python ep4_evaluation/evaluate.py` 報 `ModuleNotFoundError: No module named 'langchain_community.chat_models.vertexai'`？**
A：這是 `ragas` 的上游相依性問題——它 import 時不看有沒有用到，直接載入 `langchain_community.chat_models.vertexai`，但這個子模組在 `langchain-community >= 0.4` 已經被移除搬去 `langchain-google-vertexai`。`evaluate.py` 開頭已經塞了一個相容性 shim 繞過這個問題（我們全程用 Ollama，用不到 VertexAI）。如果你在別的腳本遇到一樣的錯誤，複製那段 shim 過去就能解。
