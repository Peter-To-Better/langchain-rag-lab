"""
Ep-2 示範 07：完整進階檢索管線
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

把 Ep-1 的骨架，在檢索前處理、檢索、檢索後處理三個地方各塞一個增強模組：
    查詢改寫（Multi-Query）→ 混合檢索（BM25 + 向量，RRF）→ 重排序（Cross-Encoder）→ 生成

--baseline 模式跳過所有增強，退回 Ep-1 的純向量 top-4，方便跟進階版對照。

預備：
    ollama pull llama3.1
    ollama pull nomic-embed-text
    uv add rank-bm25 jieba sentence-transformers
    uv run python ep2_advanced_retrieval/07_full_pipeline.py --question "..." [--baseline]
"""

import argparse
import re

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from sentence_transformers import CrossEncoder

from _labor_law import LABOR_LAW_TEXT

PROMPT = ChatPromptTemplate.from_template(
    "你是一個文件問答助理，只能根據以下參考資料回答問題，"
    "不確定就直接說不知道，不要補充資料外的內容。\n\n"
    "參考資料：\n{context}\n\n問題：{question}"
)


def zh_tokenize(text: str) -> list[str]:
    import jieba
    return [w for w in jieba.lcut(text) if w.strip()]


def load_corpus() -> list[Document]:
    parts = re.split(r"\n\n(?=第[\d\-]+條\n)", LABOR_LAW_TEXT.strip())
    return [Document(page_content=p, metadata={"article": p.split("\n")[0]}) for p in parts]


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{d.metadata['article']}] {d.page_content}" for d in docs)


def answer_baseline(question: str, docs, embeddings, llm):
    """Ep-1 骨架：純向量 top-4，沒有前處理、沒有後處理。"""
    vectorstore = Chroma.from_documents(docs, embeddings, collection_name="ep2_pipeline_baseline")
    retrieved = vectorstore.as_retriever(search_kwargs={"k": 4}).invoke(question)
    context = format_docs(retrieved)
    answer = llm.invoke(PROMPT.format(context=context, question=question)).content
    return answer, [d.metadata["article"] for d in retrieved]


def answer_advanced(question: str, docs, embeddings, llm):
    """查詢改寫 → 混合檢索 → 重排序 → 生成"""
    vectorstore = Chroma.from_documents(docs, embeddings, collection_name="ep2_pipeline_advanced")
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

    bm25 = BM25Retriever.from_documents(docs, preprocess_func=zh_tokenize)
    bm25.k = 10

    hybrid = EnsembleRetriever(retrievers=[bm25, vector_retriever], weights=[0.4, 0.6])

    # 查詢改寫：LLM 從多個角度重寫問題，分別用 hybrid 檢索再合併去重
    multi_query = MultiQueryRetriever.from_llm(retriever=hybrid, llm=llm)
    candidates = multi_query.invoke(question)

    # 重排序：Cross-Encoder 對候選精排，取 Top-5
    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
    pairs = [(question, d.page_content) for d in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    top5 = [d for _, d in ranked[:5]]

    context = format_docs(top5)
    answer = llm.invoke(PROMPT.format(context=context, question=question)).content
    return answer, [d.metadata["article"] for d in top5], len(candidates)


def main():
    parser = argparse.ArgumentParser(description="Ep-2 完整進階檢索管線")
    parser.add_argument("--question", required=True)
    parser.add_argument("--baseline", action="store_true", help="退回 Ep-1 純向量 baseline，不做任何增強")
    args = parser.parse_args()

    docs = load_corpus()
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    llm = ChatOllama(model="llama3.1", temperature=0)

    print(f"問題：{args.question}\n")

    if args.baseline:
        print("模式：baseline（Ep-1 純向量 top-4）\n")
        answer, articles = answer_baseline(args.question, docs, embeddings, llm)
        print(f"撈到：{articles}\n")
        print(f"回答：\n{answer}")
    else:
        print("模式：advanced（查詢改寫 + 混合檢索 + 重排序）\n")
        answer, articles, candidate_count = answer_advanced(args.question, docs, embeddings, llm)
        print(f"廣撒網撈回：{candidate_count} 段候選")
        print(f"重排序後 Top-5：{articles}\n")
        print(f"回答：\n{answer}")


if __name__ == "__main__":
    main()
