"""
Ep-2 示範 05：重排序 (Reranking)
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

用 Cross-Encoder 對初步檢索結果做精排，提升 Precision。
向量檢索用 Bi-Encoder（快但粗略）先粗篩一批候選，
Cross-Encoder（慢但精準）把「問題 + 文件」一起丟進模型評分，重新排序。

示範語料：勞動基準法全文，切成一條一個 Document（見 _labor_law.py）。

預備：
    uv add sentence-transformers
    uv run python ep2_advanced_retrieval/05_reranking.py
"""

import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from sentence_transformers import CrossEncoder

from _labor_law import LABOR_LAW_TEXT

parts = re.split(r"\n\n(?=第[\d\-]+條\n)", LABOR_LAW_TEXT.strip())
docs = [Document(page_content=p, metadata={"article": p.split("\n")[0]}) for p in parts]

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma.from_documents(docs, embeddings, collection_name="ep2_reranking")

query = "雇主未依規定發給資遣費會怎樣？"

# 向量粗篩：Bi-Encoder 快但粗略，先撈一大批候選
candidates = vectorstore.similarity_search(query, k=15)
print(f"查詢：{query}\n")
print("純向量粗撈 Top-5（重排前）：")
for i, doc in enumerate(candidates[:5]):
    print(f"  {i + 1}. {doc.metadata['article']}｜{doc.page_content[len(doc.metadata['article']):].strip()[:40]}")

# Cross-Encoder 精排：問題 + 文件一起丟進模型，直接判斷相關性分數
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
pairs = [(query, doc.page_content) for doc in candidates]
scores = reranker.predict(pairs)
ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)

print("\nCross-Encoder 重排後 Top-5：")
for score, doc in ranked[:5]:
    print(f"  [分數 {score:.3f}] {doc.metadata['article']}｜{doc.page_content[len(doc.metadata['article']):].strip()[:40]}")
