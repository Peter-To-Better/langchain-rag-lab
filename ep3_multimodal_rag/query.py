"""
從已建好的 Chroma 索引查詢問題，用 Ollama 生成回答。

依賴：
    ollama pull llama3.1
    ollama pull nomic-embed-text
    先跑過 build_index.py 建好 ./chroma_db
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

CHROMA_DIR = "./chroma_db"
LLM_MODEL = "llama3.1"
EMBED_MODEL = "nomic-embed-text"

PROMPT_TEMPLATE = (
    "你是一個文件問答助理，只能根據以下參考資料回答問題。"
    "如果資料中找不到答案，請明確說「根據目前的文件，我找不到相關資訊」。\n\n"
    "參考資料：\n{context}\n\n"
    "問題：{question}"
)


def format_docs(docs: list[Document]) -> str:
    parts = []
    for d in docs:
        tag = "（來自圖片描述）" if d.metadata.get("type") == "image" else ""
        page = d.metadata.get("page", "?")
        parts.append(f"[第 {page} 頁]{tag}\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def query_rag(question: str, vectorstore: Chroma, top_k: int = 4) -> str:
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    context_docs = retriever.invoke(question)
    context = format_docs(context_docs)
    answer = llm.invoke(prompt.format(context=context, question=question))
    return answer.content


def load_vectorstore() -> Chroma:
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法：uv run python ep3_multimodal_rag/query.py \"你的問題\"")
        sys.exit(1)

    question = sys.argv[1]
    vectorstore = load_vectorstore()

    print(f"問題：{question}\n")
    answer = query_rag(question, vectorstore)
    print(f"回答：\n{answer}")
