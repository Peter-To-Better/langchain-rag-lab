"""
Ep-2 示範 05：重排序 (Reranking)
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

用 Cross-Encoder 對初步檢索結果做精排，提升 Precision。
這裡示範兩種方式：
  A. Cohere Rerank API（需要 API Key）
  B. 本地 sentence-transformers Cross-Encoder（免費）

預備（選 B 的話）：
    uv add sentence-transformers
    uv run python ep2_advanced_retrieval/05_reranking.py
"""

import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

DOCS = [
    Document(page_content="Reranking 用 Cross-Encoder 把問題和文件一起比較，比 Bi-Encoder 更精準但更慢。"),
    Document(page_content="向量資料庫使用 Bi-Encoder 嵌入，能快速找到語意相近的文件。"),
    Document(page_content="深度學習需要大量 GPU 計算資源，尤其是訓練大型模型時。"),
    Document(page_content="重排序是 RAG 管線的第二道把關，在粗撈後精選最相關的結果。"),
    Document(page_content="Cohere Rerank API 提供高品質的商業 reranking 服務，效果優於本地小模型。"),
]

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma.from_documents(DOCS, embeddings)

query = "Reranking 和向量檢索有什麼不同？"

print("=== 方案 B：本地 Cross-Encoder（不需 API Key）===\n")
try:
    from sentence_transformers import CrossEncoder
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # 先粗撈
    candidates = vectorstore.similarity_search(query, k=5)

    # 用 Cross-Encoder 精排
    pairs = [(query, doc.page_content) for doc in candidates]
    scores = model.predict(pairs)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)

    print(f"查詢：{query}\n")
    print(f"重排後 Top-3：")
    for score, doc in ranked[:3]:
        print(f"  [分數 {score:.3f}] {doc.page_content[:60]}...")

except ImportError:
    print("請先安裝 sentence-transformers：uv add sentence-transformers")
    print("或改用 Cohere Rerank API：\n")
    print("    from langchain_cohere import CohereRerank")
    print("    from langchain.retrievers import ContextualCompressionRetriever")
    print("    compressor = CohereRerank(model='rerank-v3.5', top_n=3)")
    print("    retriever = ContextualCompressionRetriever(")
    print("        base_compressor=compressor,")
    print("        base_retriever=vectorstore.as_retriever(search_kwargs={'k': 10}),")
    print("    )")
