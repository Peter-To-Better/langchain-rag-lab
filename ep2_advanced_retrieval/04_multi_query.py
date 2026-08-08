"""
Ep-2 示範 04：多重查詢改寫 (Multi-Query Retriever)
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

用 LLM 把一個問題改寫成多個角度的版本，分別檢索後合併去重，提升 Recall。
示範語料：勞動基準法全文，切成一條一個 Document（見 _labor_law.py）。

預備：
    ollama pull llama3.1
    ollama pull nomic-embed-text
    uv run python ep2_advanced_retrieval/04_multi_query.py
"""

import logging
import re

from langchain_chroma import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings

from _labor_law import LABOR_LAW_TEXT

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("langchain.retrievers.multi_query")

parts = re.split(r"\n\n(?=第[\d\-]+條\n)", LABOR_LAW_TEXT.strip())
docs = [Document(page_content=p, metadata={"article": p.split("\n")[0]}) for p in parts]

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma.from_documents(docs, embeddings, collection_name="ep2_multi_query")
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

llm = ChatOllama(model="llama3.1", temperature=0)

retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm,
)

query = "勞工什麼時候可以自行離職？"
print(f"原始問題：{query}\n")

baseline_hits = base_retriever.invoke(query)
baseline_articles = [d.metadata["article"] for d in baseline_hits]
print(f"原始檢索（k=5）：{baseline_articles}\n")

print("（LLM 會生成多個改寫版本，分別檢索後合併去重）\n")
results = retriever.invoke(query)
result_articles = [d.metadata["article"] for d in results]

print(f"Multi-Query 撈回 {len(results)} 筆（已去重）：{result_articles}")
