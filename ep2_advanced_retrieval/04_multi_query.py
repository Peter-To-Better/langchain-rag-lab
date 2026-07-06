"""
Ep-2 示範 04：多重查詢改寫 (Multi-Query Retriever)
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

用 LLM 把一個問題改寫成多個角度的版本，分別檢索後合併去重，提升 Recall。

預備：
    ollama pull llama3.1
    ollama pull nomic-embed-text
    uv run python ep2_advanced_retrieval/04_multi_query.py
"""

import logging

from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("langchain.retrievers.multi_query")

DOCS = [
    Document(page_content="LangChain 的 LCEL（LangChain Expression Language）讓你用管線語法串接各種元件。"),
    Document(page_content="Prompt Engineering 是設計提示詞以引導 LLM 產出高品質回答的技術。"),
    Document(page_content="RAG 系統可以讓語言模型存取即時資料，突破訓練資料的時間限制。"),
    Document(page_content="Chain of Thought 是讓 LLM 一步步推理的技巧，能提升複雜問題的準確率。"),
    Document(page_content="向量資料庫儲存文字的語意向量，支援高效的最近鄰搜尋（ANN）。"),
]

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma.from_documents(DOCS, embeddings)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

llm = ChatOllama(model="llama3.1", temperature=0)

retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm,
)

query = "如何讓語言模型準確回答問題？"
print(f"原始問題：{query}\n")
print("（LLM 會生成多個改寫版本，分別檢索後合併去重）\n")

results = retriever.invoke(query)
print(f"\n最終撈回 {len(results)} 筆（已去重）：")
for i, doc in enumerate(results):
    print(f"  {i + 1}. {doc.page_content[:70]}...")
