"""
Ep-2 示範 06：上下文檢索 (Contextual Retrieval)
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

Anthropic 2024 的解法：在每個 chunk 嵌入之前，先用一個便宜的 LLM
幫它生成一段上下文說明，描述這個片段在整份文件裡的位置，
再把說明黏在 chunk 前面一起嵌入——chunk 被切斷後失去的脈絡，這樣補回來。

示範語料：勞動基準法全文，切成一條一個 Document（見 _labor_law.py）。

預備：
    ollama pull llama3.1
    ollama pull nomic-embed-text
    uv run python ep2_advanced_retrieval/06_contextual_retrieval.py
"""

import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

from _labor_law import LABOR_LAW_TEXT
from _labor_law_chapters import ARTICLE_CHAPTERS

parts = re.split(r"\n\n(?=第[\d\-]+條\n)", LABOR_LAW_TEXT.strip())
articles = [{"no": p.split("\n")[0], "text": p} for p in parts]

llm = ChatOllama(model="llama3.1", temperature=0)

CONTEXT_PROMPT = ChatPromptTemplate.from_template(
    "你在幫勞動基準法的法條片段生成簡短的上下文說明，"
    "描述這段出自哪一章、第幾條、規範什麼主題，50 字以內。\n\n"
    "範例——\n"
    "輸入：章節=第 三 章 工資，條號=第26條，內容=雇主不得預扣勞工工資作為違約金或賠償費用。\n"
    "輸出：（本段出自勞動基準法第三章工資，第26條，規範工資給付的保障——禁止預扣工資）\n\n"
    "換你——\n"
    "輸入：章節={chapter}，條號={article}，內容={text}\n"
    "輸出：只寫一行上下文說明，用（）包起來，不要重複輸入內容，不要加其他文字。"
)

print(f"為 {len(articles)} 個 chunk 生成上下文說明（llama3.1）...")
contextualized_docs = []
plain_docs = []
for a in articles:
    chapter = ARTICLE_CHAPTERS.get(a["no"], "")
    context = llm.invoke(
        CONTEXT_PROMPT.format(chapter=chapter, article=a["no"], text=a["text"])
    ).content.strip()
    contextualized_docs.append(
        Document(page_content=f"{context}\n{a['text']}", metadata={"article": a["no"]})
    )
    plain_docs.append(Document(page_content=a["text"], metadata={"article": a["no"]}))
print("  ✓ 完成\n")

embeddings = OllamaEmbeddings(model="nomic-embed-text")
plain_store = Chroma.from_documents(plain_docs, embeddings, collection_name="ep2_ctx_plain")
ctx_store = Chroma.from_documents(contextualized_docs, embeddings, collection_name="ep2_ctx_augmented")

test_queries = [
    "未成年人可以上大夜班嗎？",
    "輪班制換班要休息多久？",
]

for q in test_queries:
    print(f"=== 查詢：{q} ===")
    no_ctx = [d.metadata["article"] for d in plain_store.similarity_search(q, k=3)]
    with_ctx = [d.metadata["article"] for d in ctx_store.similarity_search(q, k=3)]
    print(f"無上下文 Top-3：{no_ctx}")
    print(f"有上下文 Top-3：{with_ctx}")
    print()

# 附一個範例，讓你看看上下文說明實際長怎樣
sample = next(d for d in contextualized_docs if d.metadata["article"] == "第26條")
print("--- 範例：第26條 加上上下文前後對照 ---")
print("原始：\n" + next(a["text"] for a in articles if a["no"] == "第26條"))
print("\n加上下文後：\n" + sample.page_content)
