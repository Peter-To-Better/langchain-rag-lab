"""
Ep-6 第 3 步：自然語言問題 → Cypher → 查詢 → 生成回答。

Ep-5 的可行性驗證發現一件事，這裡直接寫死在設計裡：

    **沒有 few-shot 範例，本地模型生出來的 Cypher 是 0/4 可用。**

錯法包括幻覺出資料裡沒有的西元年、引用未定義的變數、
以及用了 Cypher 根本不存在的 GROUP BY / HAVING（那是 SQL 的東西）。
加了三個範例之後變成 4/4 語法正確。

所以下面的 prompt 裡那三個範例不是裝飾品，是這條路線能不能跑的關鍵。

使用方式：
    uv run python ep5_graph_rag/query_graph.py "臺東縣在哪些疾病的發生率排名第一？"
    uv run python ep5_graph_rag/query_graph.py --show-cypher "..."
"""

import argparse
import re
import sys

from langchain_ollama import ChatOllama
from neo4j import GraphDatabase

URI = "bolt://localhost:7687"
AUTH = ("neo4j", "graphrag123")
# 實測 qwen3:8b 生 Cypher 的語意準確度比 llama3.1 好，這裡用它當翻譯器
CYPHER_MODEL = "qwen3:8b"
ANSWER_MODEL = "llama3.1"

SCHEMA = """節點：(:Disease {name}) (:County {name}) (:Country {name})
關係：(:Disease)-[:INCIDENCE {year, rate, rank}]->(:County)
      (:Disease)-[:IMPORTED_FROM {cases}]->(:Country)
註：year 一律是民國年 113。rank 1=居冠、2=居次、3=第三。rate 是每十萬人口發生率。"""

FEWSHOT = """範例1
問題：哪些疾病在彰化縣的發生率排名第一？
Cypher：MATCH (d:Disease)-[i:INCIDENCE]->(c:County {name:'彰化縣'}) WHERE i.rank = 1 RETURN d.name AS disease, i.rate AS rate

範例2
問題：登革熱境外移入最多的國家是哪一國？
Cypher：MATCH (d:Disease {name:'登革熱'})-[r:IMPORTED_FROM]->(x:Country) RETURN x.name AS country, r.cases AS cases ORDER BY r.cases DESC LIMIT 1

範例3
問題：哪個縣市是最多疾病的發生率前三名？
Cypher：MATCH (d:Disease)-[i:INCIDENCE]->(c:County) WHERE i.rank <= 3 WITH c.name AS county, count(DISTINCT d) AS n RETURN county, n ORDER BY n DESC LIMIT 5"""

# 這個 prompt 刻意「不」寫「查不到就說查不到」之類的拒答話術。
# Ep-3 踩過、Ep-4 用對照實驗證實過：只要 prompt 裡出現指定的拒答句，
# llama3.1 就傾向直接照抄那句收場，即使資料明明就在眼前。
# 實測給它 4 筆正確結果、prompt 裡有「結果是空的就說查不到」，它回「查不到。」
# 空結果的判斷交給程式碼做，不要交給模型。
ANSWER_PROMPT = """以下是從疾管署年報知識圖譜查出來的資料，請根據它回答問題。

**查詢結果有幾筆，你的回答就要涵蓋幾筆，一筆都不能漏。**
第一版只說「用一句話回答」，結果查到 4 筆卻只講了 1 筆，另外 3 筆被吞掉。
圖已經把答案完整撈回來了，在最後一步漏掉是最可惜的失敗。

問題：{question}

查詢結果（共 {n} 筆）：
{rows}

回答："""


def clean_cypher(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:cypher)?|```", "", text)
    return " ".join(text.split())


def to_cypher(question: str, llm) -> str:
    prompt = (
        "你是 Neo4j Cypher 專家。只輸出一句 Cypher，不要解釋、不要 markdown。\n\n"
        f"{SCHEMA}\n\n{FEWSHOT}\n\n問題：{question}\nCypher："
    )
    return clean_cypher(llm.invoke(prompt).content)


def run_cypher(session, cypher: str):
    return session.run(cypher).data()


def format_rows(rows: list[dict]) -> str:
    """把 Neo4j 回來的 dict 排成人看得懂的行，不要直接把 Python repr 丟給模型。"""
    lines = []
    for row in rows[:20]:
        lines.append("- " + "，".join(f"{k}：{v}" for k, v in row.items()))
    return "\n".join(lines)


def answer(question: str, rows, llm) -> str:
    # 空結果由程式碼判斷，不要讓模型自己決定要不要拒答（見 ANSWER_PROMPT 的註解）
    if not rows:
        return "查不到符合條件的資料。"
    return llm.invoke(
        ANSWER_PROMPT.format(
            question=question, rows=format_rows(rows), n=len(rows)
        )
    ).content.strip()


def ask(question: str, session, cypher_llm, answer_llm, show_cypher=False):
    cypher = to_cypher(question, cypher_llm)
    if show_cypher:
        print(f"  Cypher: {cypher}")
    try:
        rows = run_cypher(session, cypher)
    except Exception as exc:
        return {
            "cypher": cypher, "rows": None, "error": f"{type(exc).__name__}",
            "answer": f"Cypher 執行失敗：{type(exc).__name__}",
        }
    return {
        "cypher": cypher, "rows": rows, "error": None,
        "answer": answer(question, rows, answer_llm),
    }


def main():
    parser = argparse.ArgumentParser(description="Graph RAG 問答（Ep-6）")
    parser.add_argument("question", nargs="?", help="要問的問題")
    parser.add_argument("--show-cypher", action="store_true", help="印出生成的 Cypher")
    args = parser.parse_args()

    if not args.question:
        print("用法：uv run python ep5_graph_rag/query_graph.py \"你的問題\"")
        sys.exit(1)

    driver = GraphDatabase.driver(URI, auth=AUTH)
    cypher_llm = ChatOllama(model=CYPHER_MODEL, temperature=0)
    answer_llm = ChatOllama(model=ANSWER_MODEL, temperature=0)

    with driver.session() as session:
        result = ask(args.question, session, cypher_llm, answer_llm, args.show_cypher)

    print(f"問題：{args.question}")
    if args.show_cypher and not result["error"]:
        print(f"查到 {len(result['rows'])} 筆")
    print(f"回答：{result['answer']}")
    driver.close()


if __name__ == "__main__":
    main()
