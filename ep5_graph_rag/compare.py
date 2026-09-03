"""
Ep-6 第 4 步：向量 RAG vs Graph RAG，同一批問題直接對打。

題目刻意分兩族，因為 Ep-4 教過的事：**只挑對自己有利的題目跟憑感覺沒兩樣。**

    單跳題：答案就在某一段文字裡，向量 RAG 本來就該答得出來。
            Graph RAG 在這裡不該有優勢，甚至可能因為抽取階段漏東西而更差。
    多跳題：答案分散在多個章節，需要聚合或比較。向量檢索結構上做不到。

如果 Graph RAG 只在多跳題贏、單跳題持平或小輸，那才是誠實的結論。

使用方式：
    uv run python ep5_graph_rag/compare.py            # 兩邊都跑
    uv run python ep5_graph_rag/compare.py --only graph
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import fitz
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).parent))
from extract_all import CHAPTERS  # noqa: E402
from query_graph import ANSWER_MODEL, AUTH, CYPHER_MODEL, URI, ask  # noqa: E402

CHROMA_DIR = Path(__file__).parent / "compare_chroma"
OUT = Path(__file__).parent / "compare_results.json"
VECTOR_TOP_K = 12

VECTOR_PROMPT = (
    "你是文件問答助理，只能根據以下參考資料回答問題。\n\n"
    "參考資料：\n{context}\n\n問題：{question}"
)

# 標準答案全部人工從 PDF 核對，或由已驗證的抽取結果推得（原則同 Ep-4 的 testset.py）
TESTSET = [
    # ── 單跳題：答案在單一段落裡 ──────────────────────────────
    {
        "id": "s1", "hop": "單跳",
        "q": "113年麻疹確定病例發生率最高的縣市是哪裡？",
        "gold": "彰化縣（每十萬人口 1.05）",
    },
    {
        "id": "s2", "hop": "單跳",
        "q": "結核病發生率最高的縣市是哪裡？",
        "gold": "屏東縣（每十萬人口 46.84）",
    },
    {
        "id": "s3", "hop": "單跳",
        "q": "登革熱境外移入病例最多的感染國家是哪一國？",
        "gold": "印尼（96 例）",
    },
    # ── 多跳題：答案分散在多個章節，要聚合或比較 ────────────────
    {
        "id": "m1", "hop": "多跳",
        "q": "臺東縣在哪些疾病的發生率排名第一？",
        "gold": "梅毒 63.54、流感 22.29、人類免疫缺乏病毒感染 6.16、侵襲性肺炎鏈球菌感染症 2.37，共 4 種",
    },
    {
        "id": "m2", "hop": "多跳",
        "q": "哪些傳染病的發生率冠軍縣市是高雄市？",
        "gold": "登革熱 6.40 與類鼻疽 3.25，共 2 種",
    },
    {
        "id": "m3", "hop": "多跳",
        "q": "哪個縣市進入最多疾病的發生率前三名？",
        "gold": "臺東縣，共 7 種疾病",
    },
    {
        "id": "m4", "hop": "多跳",
        "q": "有哪些縣市同時是三種以上疾病的發生率前三名？",
        "gold": "臺東縣 7、新北市 6、花蓮縣 4、屏東縣 4、基隆市 3、高雄市 3、臺南市 3、彰化縣 3、臺北市 3，共 9 個縣市",
    },
]


def build_vector_index(pdf_path: str) -> Chroma:
    doc = fitz.open(pdf_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    docs = []
    for disease, start, end in CHAPTERS:
        for page in range(start, min(end, len(doc))):
            for chunk in splitter.split_text(doc[page].get_text().strip()):
                if chunk.strip():
                    docs.append(Document(page_content=chunk,
                                         metadata={"disease": disease, "page": page}))
    print(f"向量索引：18 章切成 {len(docs)} 個 chunk")
    shutil.rmtree(CHROMA_DIR, ignore_errors=True)
    return Chroma.from_documents(
        docs, OllamaEmbeddings(model="nomic-embed-text"),
        persist_directory=str(CHROMA_DIR),
    )


def run_vector(item, vectorstore, llm) -> dict:
    retriever = vectorstore.as_retriever(search_kwargs={"k": VECTOR_TOP_K})
    context = "\n\n".join(d.page_content for d in retriever.invoke(item["q"]))
    answer = llm.invoke(VECTOR_PROMPT.format(context=context, question=item["q"]))
    return {"answer": " ".join(answer.content.split())}


def main():
    parser = argparse.ArgumentParser(description="向量 RAG vs Graph RAG（Ep-6）")
    parser.add_argument("--pdf", default="infection-report.pdf")
    parser.add_argument("--only", choices=["vector", "graph"])
    args = parser.parse_args()

    results = []
    vectorstore = vector_llm = None
    if args.only != "graph":
        vectorstore = build_vector_index(args.pdf)
        vector_llm = ChatOllama(model=ANSWER_MODEL, temperature=0)

    driver = cypher_llm = answer_llm = None
    if args.only != "vector":
        driver = GraphDatabase.driver(URI, auth=AUTH)
        cypher_llm = ChatOllama(model=CYPHER_MODEL, temperature=0)
        answer_llm = ChatOllama(model=ANSWER_MODEL, temperature=0)

    # 注意：不要在迴圈外開一個 session 撐完全程。
    # 每題中間夾著幾十秒的 LLM 呼叫，session 握太久 Neo4j 會把連線判定為
    # defunct，接著整批評估就死在 ServiceUnavailable（實測卡了 1317 秒才報錯）。
    # 每題開一個新 session，成本可以忽略。
    try:
        for item in TESTSET:
            print(f"\n{'=' * 66}")
            print(f"[{item['hop']}] {item['q']}")
            print(f"標準答案：{item['gold']}")
            row = {**item}

            if vectorstore is not None:
                started = time.time()
                out = run_vector(item, vectorstore, vector_llm)
                row["vector"] = out["answer"]
                print(f"\n  向量 RAG（top_k={VECTOR_TOP_K}，{time.time() - started:.0f}s）")
                print(f"    {out['answer'][:190]}")

            if driver is not None:
                started = time.time()
                with driver.session() as session:
                    out = ask(item["q"], session, cypher_llm, answer_llm)
                row["graph"] = out["answer"]
                row["cypher"] = out["cypher"]
                row["graph_rows"] = len(out["rows"]) if out["rows"] is not None else None
                row["graph_error"] = out["error"]
                print(f"\n  Graph RAG（{time.time() - started:.0f}s）")
                print(f"    Cypher: {out['cypher'][:120]}")
                if out["error"]:
                    print(f"    ✗ 執行失敗：{out['error']}")
                else:
                    print(f"    查到 {len(out['rows'])} 筆 → {out['answer'][:170]}")

            results.append(row)
    finally:
        if driver:
            driver.close()

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\n\n✓ 已寫入 {OUT}")
    print("接下來要人工判定每一題誰答對，不要用模型自己評自己（Ep-4 的教訓）。")


if __name__ == "__main__":
    main()
