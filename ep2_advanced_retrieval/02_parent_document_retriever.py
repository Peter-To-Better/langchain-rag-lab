"""
Ep-2 示範 02：父子文件檢索 (Parent Document Retriever)
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

示範語料：勞動基準法全文（見 _labor_law.py）
核心矛盾：chunk 切小一點，檢索比較準；但 chunk 太小，餵給 LLM 的上下文又不夠。
父子分割同時拿到兩者的好處——檢索用小 chunk（子文件），命中後還原成大段落（父文件）。

預備：
    ollama pull nomic-embed-text
    uv run python ep2_advanced_retrieval/02_parent_document_retriever.py
"""

from langchain_chroma import Chroma
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import InMemoryStore
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from _labor_law import LABOR_LAW_TEXT

embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 父文件：切大塊，保留完整上下文（用「第 N 條」當自然邊界，2000 字綽綽有餘裝下好幾條）
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=0)
# 子文件：切小塊，檢索時精準命中
child_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0)

vectorstore = Chroma(collection_name="ep2_parent_doc", embedding_function=embeddings)
store = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

retriever.add_documents([Document(page_content=LABOR_LAW_TEXT)])

child_count = len(list(vectorstore.get()["ids"]))
parent_count = len(list(store.yield_keys()))
print(f"父文件（大段落）：{parent_count} 塊（chunk_size=2000）")
print(f"子文件（小 chunk）：{child_count} 塊（chunk_size=200，用來檢索）\n")

query = "資遣費要怎麼計算？"
print(f"查詢：{query}\n")

# 對照組：如果直接用「子 chunk」的向量庫查，不還原成父文件，會拿到什麼？
child_hits = vectorstore.similarity_search(query, k=2)
print("--- 如果直接回傳子 chunk（未還原，可能斷章取義）---")
for i, doc in enumerate(child_hits):
    print(f"[{i + 1}] {doc.page_content.strip()[:80]}")

print("\n--- 父子分割還原後（回傳完整段落）---")
parent_hits = retriever.invoke(query)
for i, doc in enumerate(parent_hits):
    preview = doc.page_content.strip().replace("\n", " ")[:150]
    print(f"[{i + 1}] {preview}...")
