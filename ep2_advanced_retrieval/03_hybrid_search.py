"""
Ep-2 示範 03：混合檢索 (Hybrid Search)
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

BM25（關鍵字）+ 向量（語意），用 RRF 合併排名。
示範語料：勞動基準法全文，切成一條一個 Document（見 _labor_law.py）。

預備：
    uv add rank-bm25 jieba
    ollama pull nomic-embed-text
    uv run python ep2_advanced_retrieval/03_hybrid_search.py
"""

import re

import jieba
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from _labor_law import LABOR_LAW_TEXT


def zh_tokenize(text: str) -> list[str]:
    """BM25 預設用空白斷詞，中文沒有空白，要自己斷詞才有意義。"""
    return [w for w in jieba.lcut(text) if w.strip()]


# 一條法條 = 一個 Document
parts = re.split(r"\n\n(?=第[\d\-]+條\n)", LABOR_LAW_TEXT.strip())
docs = [Document(page_content=p, metadata={"article": p.split("\n")[0]}) for p in parts]

# BM25 — 擅長精確關鍵字
bm25 = BM25Retriever.from_documents(docs, preprocess_func=zh_tokenize)
bm25.k = 3

# 向量 — 擅長語意理解
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma.from_documents(docs, embeddings, collection_name="ep2_hybrid")
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# RRF 混合
hybrid = EnsembleRetriever(
    retrievers=[bm25, vector_retriever],
    weights=[0.4, 0.6],
)

queries = [
    "第38條特別休假",       # 精確字詞查詢，BM25 較強
    "開除員工",              # 語意查詢，向量較強
    "輪班制的休息時間規定",   # 混合型，兩邊都要
]

for q in queries:
    print(f"=== 查詢：{q} ===")

    bm25_hits = {d.metadata["article"] for d in bm25.invoke(q)}
    vector_hits = {d.metadata["article"] for d in vector_retriever.invoke(q)}
    hybrid_hits = [d.metadata["article"] for d in hybrid.invoke(q)]

    print(f"BM25   Top-3：{sorted(bm25_hits)}")
    print(f"向量   Top-3：{sorted(vector_hits)}")
    print(f"RRF 混合 Top-3：{hybrid_hits[:3]}")
    print(f"差異：BM25 獨有 {bm25_hits - vector_hits}｜向量獨有 {vector_hits - bm25_hits}")
    print()
