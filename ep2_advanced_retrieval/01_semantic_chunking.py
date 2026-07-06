"""
Ep-2 示範 01：語意分割 (Semantic Chunking)
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

預備：
    ollama pull nomic-embed-text
    uv run python ep2_advanced_retrieval/01_semantic_chunking.py
"""

from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings

# 語意分割對語意差異明顯的內容效果最好。
# 這裡用三個明顯不同主題的段落來示範：技術架構、自然地理、廚飲文化。
SAMPLE_TEXT = """
LangChain is a framework for developing applications powered by large language models.
It provides a standard interface for interacting with different LLMs, embeddings, and vector stores.
The core abstraction is the "chain" — a sequence of calls to models, tools, or transformations.
LCEL (LangChain Expression Language) uses the pipe operator to compose components into pipelines.
This modular design makes it easy to swap out individual components without rewriting the whole system.
Retrieval-Augmented Generation (RAG) is one of the most common patterns built with LangChain.
In RAG, a retriever fetches relevant documents from a knowledge base before the LLM generates a response.

The Amazon rainforest covers more than 5.5 million square kilometers across South America.
It is home to an estimated 10% of all species on Earth, including over 40,000 plant species.
The Amazon River discharges more freshwater into the ocean than any other river in the world.
Climate change and deforestation are threatening this ecosystem at an unprecedented rate.
Scientists estimate that 17% of the rainforest has already been lost in the past 50 years.
Indigenous communities have lived sustainably in the Amazon for thousands of years.

Ramen is a Japanese noodle dish that originated from Chinese wheat noodles imported in the 19th century.
Each region of Japan has developed its own distinct style — Sapporo is known for miso ramen, while Hakata is famous for tonkotsu.
The broth is typically simmered for many hours to develop a deep, complex flavor.
Toppings commonly include chashu pork, soft-boiled eggs, nori, and bamboo shoots.
The dish gained international popularity in the latter half of the 20th century.
"""

embeddings = OllamaEmbeddings(model="nomic-embed-text")

splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=70,  # 取語意距離前 30% 的跳躍點切割
)

docs = [d for d in splitter.create_documents([SAMPLE_TEXT]) if d.page_content.strip()]

print(f"原始文字長度：{len(SAMPLE_TEXT)} 字")
print(f"語意分割結果：{len(docs)} 個 chunk\n")
for i, doc in enumerate(docs):
    print(f"--- Chunk {i + 1} ---")
    print(doc.page_content.strip())
    print()
