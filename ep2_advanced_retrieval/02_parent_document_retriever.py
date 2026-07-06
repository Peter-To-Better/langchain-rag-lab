"""
Ep-2 示範 02：父子文件檢索 (Parent Document Retriever)
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

小 chunk 精準命中，大 chunk 完整回傳給 LLM。

預備：
    ollama pull nomic-embed-text
    uv run python ep2_advanced_retrieval/02_parent_document_retriever.py
"""

from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_core.stores import InMemoryStore
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

SAMPLE_DOCS = [
    Document(
        page_content=(
            "RAG（Retrieval-Augmented Generation）是一種結合檢索與生成的架構。"
            "它先從知識庫中撈出相關資料，再把這些資料提供給語言模型生成回答。"
            "這樣可以讓 LLM 使用最新的、私有的資料，而不受訓練資料截止日期限制。"
            "RAG 的核心管線分為兩個階段：索引階段和查詢階段。"
            "索引階段負責把文件切塊、嵌入、存進向量庫。"
            "查詢階段則是把問題嵌入、撈出相似 chunk、再交給 LLM 生成。"
        )
    ),
    Document(
        page_content=(
            "向量嵌入（Embedding）是把文字轉成數字向量的技術。"
            "語意相近的文字，它們的向量在空間中也會比較靠近。"
            "常見的嵌入模型有 OpenAI 的 text-embedding-3-small 和開源的 nomic-embed-text。"
            "嵌入維度通常在 768 到 3072 之間，維度越高表達能力越強，但也越耗資源。"
        )
    ),
]

child_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40)

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(embedding_function=embeddings)
store = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

retriever.add_documents(SAMPLE_DOCS)

query = "RAG 是什麼？有哪些階段？"
results = retriever.invoke(query)

print(f"查詢：{query}\n")
print(f"撈回 {len(results)} 筆父文件（完整上下文）：\n")
for i, doc in enumerate(results):
    print(f"--- 結果 {i + 1} ---")
    print(doc.page_content[:200], "...")
    print()
