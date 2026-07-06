"""
Ep-2 示範 03：混合檢索 (Hybrid Search)
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

BM25（關鍵字）+ 向量（語意），用 RRF 合併排名。

預備：
    uv add rank-bm25
    ollama pull nomic-embed-text
    uv run python ep2_advanced_retrieval/03_hybrid_search.py
"""

from langchain_classic.retrievers import EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

DOCS = [
    Document(page_content="RTX-4090 是 NVIDIA 2022 年推出的旗艦顯示卡，擁有 24GB GDDR6X 記憶體。"),
    Document(page_content="向量檢索使用語意相似度在知識庫中找到最相關的文件片段。"),
    Document(page_content="GPU 加速對於訓練深度學習模型至關重要，可以大幅縮短訓練時間。"),
    Document(page_content="RTX-4080 的效能比 RTX-4090 低約 20%，但價格也便宜許多。"),
    Document(page_content="BM25 是基於詞頻和逆文件頻率的關鍵字檢索算法，對精確詞彙匹配效果好。"),
]

# BM25 — 擅長精確關鍵字
bm25 = BM25Retriever.from_documents(DOCS)
bm25.k = 3

# 向量 — 擅長語意理解
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma.from_documents(DOCS, embeddings)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# RRF 混合
hybrid = EnsembleRetriever(
    retrievers=[bm25, vector_retriever],
    weights=[0.4, 0.6],  # 可依資料特性調整
)

queries = [
    "RTX-4090 有多少記憶體？",   # 關鍵字查詢，BM25 較強
    "怎麼加速深度學習訓練？",      # 語意查詢，向量較強
]

for q in queries:
    print(f"查詢：{q}")
    results = hybrid.invoke(q)
    for i, doc in enumerate(results):
        print(f"  {i + 1}. {doc.page_content[:60]}...")
    print()
