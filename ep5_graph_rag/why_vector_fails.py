"""
Ep-5：向量 RAG 在「跨文件聚合」問題上會怎麼壞掉。

這支腳本不是要證明向量 RAG 很爛——Ep-1 到 Ep-4 都在用它，而且單跳事實題它很好用。
這裡要示範的是它一個**結構性**的限制：

    chunk 是「一段文字」，沒有實體邊界。

當語料裡有很多結構雷同的章節（這份年報有 18 種疾病，每章都是
「性別 → 年齡別 → 地區別」同一個模板），檢索撈回來的片段彼此長得很像，
LLM 就可能把 A 疾病的數字接到 B 疾病身上。

而且失敗方式比「答不出來」更麻煩：**它會很有自信地講錯**。

使用方式：
    uv run python ep5_graph_rag/why_vector_fails.py --pdf infection-report.pdf

預備：
    ollama pull nomic-embed-text
    ollama create llama3.1-extract -f ep5_graph_rag/Modelfile.extract
"""

import argparse
import shutil
from pathlib import Path

import fitz
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

LLM_MODEL = "llama3.1-extract"
EMBED_MODEL = "nomic-embed-text"
CHROMA_DIR = Path(__file__).parent / "spike_chroma"

# 只取 4 個疾病章節就夠示範了。挑的標準是「發生率冠軍縣市各不相同」，
# 這樣才看得出檢索有沒有把疾病跟縣市配對錯。
CHAPTERS = {
    "麻疹": (81, 85),
    "登革熱": (127, 135),
    "結核病": (111, 124),
    "梅毒": (165, 169),
}

PROMPT = (
    "你是文件問答助理，只能根據以下參考資料回答問題，"
    "不確定就直接說不知道。\n\n參考資料：\n{context}\n\n問題：{question}"
)

# 標準答案是人工從 PDF 逐字核對的（原則同 Ep-4 的 testset.py）
QUESTIONS = [
    {
        "q": "哪些傳染病的發生率冠軍縣市是高雄市？",
        "answer": "只有登革熱（每十萬人口 6.40 居冠）",
        "why": "答案分散在 4 個章節，要全部看過才知道只有一個符合",
    },
    {
        "q": "臺東縣在哪些疾病的發生率排名第一？",
        "answer": "梅毒（每十萬人口 63.54 居冠）",
        "why": "63.54 這個數字只屬於梅毒，接到別的疾病上就是錯的",
    },
    {
        "q": "有哪些縣市同時是兩種以上疾病的發生率前三名？",
        "answer": "沒有（這 4 種疾病的前三名縣市完全不重疊）",
        "why": "要對 4 個章節的前三名做交集，這是聚合運算不是檢索",
    },
]


def build_index(pdf_path: str) -> Chroma:
    doc = fitz.open(pdf_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)

    docs = []
    for disease, (start, end) in CHAPTERS.items():
        for page in range(start, min(end, len(doc))):
            for chunk in splitter.split_text(doc[page].get_text().strip()):
                if chunk.strip():
                    docs.append(Document(
                        page_content=chunk,
                        metadata={"disease": disease, "page": page},
                    ))

    print(f"4 個疾病章節切成 {len(docs)} 個 chunk")
    shutil.rmtree(CHROMA_DIR, ignore_errors=True)
    return Chroma.from_documents(
        docs, OllamaEmbeddings(model=EMBED_MODEL), persist_directory=str(CHROMA_DIR)
    )


def main():
    parser = argparse.ArgumentParser(description="向量 RAG 的跨文件聚合失敗示範（Ep-5）")
    parser.add_argument("--pdf", default="infection-report.pdf")
    parser.add_argument("--top-k", nargs="*", type=int, default=[4, 12])
    args = parser.parse_args()

    vectorstore = build_index(args.pdf)
    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    for item in QUESTIONS:
        print(f"\n{'=' * 68}")
        print(f"問題：{item['q']}")
        print(f"標準答案：{item['answer']}")
        print(f"難在哪：{item['why']}")
        print("=" * 68)

        for k in args.top_k:
            retriever = vectorstore.as_retriever(search_kwargs={"k": k})
            context = "\n\n".join(d.page_content for d in retriever.invoke(item["q"]))
            answer = llm.invoke(
                PROMPT.format(context=context, question=item["q"])
            ).content.strip()
            print(f"\n  [top_k={k}] {' '.join(answer.split())[:220]}")

    print("\n" + "=" * 68)
    print("重點不是分數高低，是失敗的『形狀』：")
    print("  1. 它不會說「我撈不齊」，而是拿撈到的片段直接組一個答案出來")
    print("  2. 數字可能是對的，但被接到錯誤的疾病身上（chunk 沒有實體邊界）")
    print("  3. 調大 top_k 不會變好，反而給了它更多素材去編")


if __name__ == "__main__":
    main()
