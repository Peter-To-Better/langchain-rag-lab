"""
Ep-2 示範 01：語意分割 (Semantic Chunking) vs 固定字數切割
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

示範語料：勞動基準法全文（見 _labor_law.py）

預備：
    ollama pull nomic-embed-text
    uv run python ep2_advanced_retrieval/01_semantic_chunking.py
"""

from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from _labor_law import LABOR_LAW_TEXT

embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 固定字數切割（Ep-1 步驟 2 的陽春版本，當對照組）
# chunk_size 抓在法條平均長度附近，這樣才是公平對照——
# 硬要塞到 500 字會把好幾條法條合併成一塊，失去比較意義。
fixed_splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=30)
fixed_chunks = fixed_splitter.split_text(LABOR_LAW_TEXT)

# 語意分割：中文一定要傳 sentence_split_regex，否則預設用英文標點（. ? !）
# 斷句，中文完全找不到句子邊界，整份會被當成一句 → 只切出 1 塊。
semantic_splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=85,  # 取語意距離前 15% 的跳躍點切割
    sentence_split_regex=r"(?<=[。！？；\n])",  # 中文標點斷句
)
semantic_docs = semantic_splitter.create_documents([LABOR_LAW_TEXT])
semantic_chunks = [d.page_content for d in semantic_docs if d.page_content.strip()]

print(f"原始文字長度：{len(LABOR_LAW_TEXT)} 字\n")
print(f"固定字數切割：{len(fixed_chunks)} 塊（chunk_size=250, overlap=30）")
print(f"語意分割　　：{len(semantic_chunks)} 塊（percentile 85）\n")

print("--- 語意分割前 3 塊（看切點是否落在「第 X 條」邊界）---")
for i, chunk in enumerate(semantic_chunks[:3]):
    preview = chunk.strip().replace("\n", " ")[:80]
    print(f"[{i + 1}] {preview}...")

print("\n--- 固定字數切割前 3 塊（對照）---")
for i, chunk in enumerate(fixed_chunks[:3]):
    preview = chunk.strip().replace("\n", " ")[:80]
    print(f"[{i + 1}] {preview}...")
