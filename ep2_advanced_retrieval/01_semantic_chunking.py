"""
Ep-2 示範 01：語意分割 (Semantic Chunking)
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

預備：
    ollama pull nomic-embed-text
    uv run python ep2_advanced_retrieval/01_semantic_chunking.py
"""

from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings

SAMPLE_TEXT = """
LangChain 是一個用來開發 LLM 應用的框架，提供豐富的工具鏈。
它的核心概念是「鏈」，把多個元件串連成一條處理管線。

向量資料庫是 RAG 系統的關鍵元件，負責儲存文字的語意向量。
常見選擇有 Chroma、Pinecone、Weaviate 等。

Ollama 讓你在本地機器上跑開源 LLM，不需要 API key，隱私有保障。
它支援 llama3、mistral、phi3 等主流模型，也支援多模態的視覺模型。
"""

embeddings = OllamaEmbeddings(model="nomic-embed-text")

splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile",  # 用百分位數判斷話題是否轉換
)

docs = splitter.create_documents([SAMPLE_TEXT])

print(f"原始文字長度：{len(SAMPLE_TEXT)} 字")
print(f"語意分割結果：{len(docs)} 個 chunk\n")
for i, doc in enumerate(docs):
    print(f"--- Chunk {i + 1} ---")
    print(doc.page_content.strip())
    print()
