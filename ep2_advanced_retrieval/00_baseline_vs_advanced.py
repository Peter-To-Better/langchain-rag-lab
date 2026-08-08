"""
Ep-2 示範 00：Ep-1 baseline vs Ep-2 進階管線，同題對照
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-2

同一份勞動基準法、同一個問題、同一個 llama3.1、同一段 prompt——
只差在檢索方式：Ep-1 的純向量 top-4，還是 Ep-2 的查詢改寫 + 混合檢索 + 重排序。

預備：
    ollama pull llama3.1
    ollama pull nomic-embed-text
    uv add rank-bm25 jieba sentence-transformers
    uv run python ep2_advanced_retrieval/00_baseline_vs_advanced.py --question "..."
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


def run_baseline(question, docs, embeddings, llm):
    vectorstore = Chroma.from_documents(docs, embeddings, collection_name="ep2_cmp_baseline")
    retrieved = vectorstore.as_retriever(search_kwargs={"k": 4}).invoke(question)
    answer = llm.invoke(PROMPT.format(context=format_docs(retrieved), question=question)).content
    return answer, [d.metadata["article"] for d in retrieved]


def run_advanced(question, docs, embeddings, llm):
    vectorstore = Chroma.from_documents(docs, embeddings, collection_name="ep2_cmp_advanced")
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
    bm25 = BM25Retriever.from_documents(docs, preprocess_func=zh_tokenize)
    bm25.k = 10
    hybrid = EnsembleRetriever(retrievers=[bm25, vector_retriever], weights=[0.4, 0.6])
    multi_query = MultiQueryRetriever.from_llm(retriever=hybrid, llm=llm)
    candidates = multi_query.invoke(question)

    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
    scores = reranker.predict([(question, d.page_content) for d in candidates])
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    top5 = [d for _, d in ranked[:5]]

    answer = llm.invoke(PROMPT.format(context=format_docs(top5), question=question)).content
    return answer, [d.metadata["article"] for d in top5]


def main():
    parser = argparse.ArgumentParser(description="Ep-1 baseline vs Ep-2 進階管線對照")
    parser.add_argument("--question", required=True)
    args = parser.parse_args()

    docs = load_corpus()
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    llm = ChatOllama(model="llama3.1", temperature=0)

    print(f"問題：{args.question}\n")

    print("=== Ep-1 baseline（純向量 top-4）===")
    b_answer, b_articles = run_baseline(args.question, docs, embeddings, llm)
    print(f"撈到：{b_articles}")
    print(f"回答：{b_answer}\n")

    print("=== Ep-2 進階（查詢改寫 + 混合檢索 + 重排序）===")
    a_answer, a_articles = run_advanced(args.question, docs, embeddings, llm)
    print(f"撈到：{a_articles}")
    print(f"回答：{a_answer}\n")

    overlap = set(b_articles) & set(a_articles)
    print(f"兩邊撈到的段落重疊：{overlap or '（完全不重疊）'}")


if __name__ == "__main__":
    main()
