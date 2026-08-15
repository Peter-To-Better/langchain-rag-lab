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
    ├── testset.py                #   ← 8 題測試集 + 人工核對的標準答案（麻疹章節）
    ├── collect.py                #   ← 步驟 1：六種 RAG 設定各跑一次，收集真實輸出
    ├── evaluate.py               #   ← 步驟 2：用本地 Ollama 當裁判打分數
    ├── report.py                 #   ← 步驟 3：整理成對照表，並驗證指標本身準不準
    ├── graded.json               #   人工判定每個設定每一題有沒有答對（指標的基準）
    ├── Modelfile.judge           #   放大 context 的裁判模型定義（不然評估會卡住）
    ├── collected/                #   collect.py 的產出（RAGAS 資料集 + 圖片轉述快取）
    ├── results/                  #   evaluate.py 的產出（每個設定的分數）
    └── indexes/                  #   三種索引變體（純文字 / 轉述 / 轉述+上下文）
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

Ep-4 不是「隨便找幾筆資料打分數」，而是拿評估去回答一個具體問題：
**Ep-3 那三個坑，到底哪一個真的有差？**

所以它分兩步跑——先收集「真的跑出來」的輸出，再打分數。
評估資料集必須是實跑產物，手寫的資料集評出來的分數沒有意義。

```bash
# 先準備 Ep-3 的示範文件（麻疹章節，4 頁 3 張圖）
curl -L -o infection-report.pdf \
  "https://www.cdc.gov.tw/Uploads/infectionreport/5f6d88aa-760c-4f04-ba10-688c5479b2c1.pdf"
uv run python -c "
import fitz
src = fitz.open('infection-report.pdf')
out = fitz.open()
out.insert_pdf(src, from_page=81, to_page=84)
out.save('measles-chapter.pdf')
"

# 步驟 1：六種設定各跑一次 8 題，收集真實的檢索內容與回答（約 10 分鐘）
uv run python ep4_evaluation/collect.py --pdf measles-chapter.pdf

# 步驟 2：用本地 Ollama 當裁判打分數
# 先建放大 context 的裁判模型，不然評估會「卡住不報錯」（見常見問題）
ollama create llama3.1-judge -f ep4_evaluation/Modelfile.judge

uv run python ep4_evaluation/evaluate.py --config ctx_k9   # 單一設定
uv run python ep4_evaluation/evaluate.py --all             # 全部設定（很慢，約 1 小時）

# 只想先確認流程跑得通，就跑一個指標
uv run python ep4_evaluation/evaluate.py --config ctx_k9 --metrics faithfulness

# 步驟 3：整理成對照表
uv run python ep4_evaluation/report.py                            # 各設定 × 各指標
uv run python ep4_evaluation/report.py --per-question faithfulness # 逐題看
uv run python ep4_evaluation/report.py --correlate                 # ← 最重要的一個
```

`--correlate` 會把 RAGAS 分數跟 `graded.json` 的人工判定擺在一起，
算出每個指標在「答對」與「答錯」兩群的平均分差距：

```
指標                    答對均分   答錯均分    差距
Answer Relevancy         0.556     0.150    0.406   ← 分得開，可信
Faithfulness             0.556     0.250    0.306
Ctx Precision            0.494     0.333    0.161
Ctx Recall               0.750     0.733    0.017   ← 幾乎分不開
```

**這一步比分數本身更重要。** 一個分不開答對與答錯的指標，
在你的語料上就是雜訊——拿它來做優化決策，比憑感覺還糟。

六種設定分別對應 Ep-3 踩過的坑，可以直接看出「哪一招真的有效」：

| 設定 | 索引內容 | top_k | prompt |
|------|---------|:-----:|--------|
| `text_k4` | 只有文字（等同 Ep-1） | 4 | 預設 |
| `text_k9` | 只有文字 | 9 | 預設 |
| `caption_k4` | 文字 + 圖片轉述（不接上下文） | 4 | 預設 |
| `ctx_k4` | 文字 + 圖片轉述（接同頁文字） | 4 | 預設 |
| `ctx_k9` | 文字 + 圖片轉述（接同頁文字） | 9 | 預設 ← Ep-3 最終版 |
| `ctx_k9_strict` | 同上 | 9 | 指定拒答話術 |

測試集在 `testset.py`，8 題的標準答案都是人工從 PDF 逐字核對的——
**不能拿模型自己的輸出當標準答案**，那等於讓模型改自己的考卷。

> 分數會因為本地小模型（`llama3.1`）當裁判而有波動，同一批資料跑兩次不會完全一樣。
> 本地裁判適合看「不同設定之間的相對高低」，不適合當絕對分數看。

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

**Q：評估跑到一半「卡住不動」，也不報錯？**
A：十之八九是裁判模型的 context window 爆了。RAGAS 的裁判 prompt 會把「檢索到的每個 chunk」整包塞進去，`top_k=9` 的中文語料大約 3,200 字元，加上 RAGAS 自己的指令與範例，會超過 `llama3.1` 在 Ollama 的預設 4096 context。症狀不是報錯，是**整個卡住**，非常難查。

解法是另外建一個放大 context 的裁判模型（`evaluate.py` 預設就是用這個）：

```bash
ollama create llama3.1-judge -f ep4_evaluation/Modelfile.judge
```

注意：透過 OpenAI 相容端點傳 `extra_body={"options": {"num_ctx": 8192}}` **沒有用**，會被靜默忽略——用 `ollama ps` 看 `CONTEXT` 欄位就知道還是 4096。

**Q：`ragas.metrics` 一直跳 DeprecationWarning，叫我改用 `ragas.metrics.collections`，照做卻壞掉？**
A：這是 Ollama 使用者會踩的坑。舊版寫法 `LangchainLLMWrapper(ChatOllama(...))` 在新版 `collections` 指標下不能用——它們要的是 `InstructorBaseRagasLLM`。Ollama 得改走它的 OpenAI 相容端點：

```python
from openai import AsyncOpenAI
from ragas.llms import llm_factory

client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
llm = llm_factory("llama3.1-judge", provider="openai", client=client)
```

`evaluate.py` 的 `build_judges()` 就是這個寫法，可以直接抄。

**Q：本地裁判給的分數看起來怪怪的？**
A：那是真的怪。實測 `llama3.1` 會給一個「答案逐字出現在檢索內容裡」的正確回答 Faithfulness **0.00**，卻給一個答得很含糊的回答 1.00。本地小模型當裁判的誤差**不是隨機分布**的，所以連「相對比較」都要小心。真的要下結論，建議換更強的裁判模型再跑一次。
