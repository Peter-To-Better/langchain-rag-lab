"""
Ep-5 可行性驗證第 2 步：本地模型生得出可用的 Cypher 嗎？

這是整條 Text2Cypher 路線的單點風險。如果本地模型生不出正確的 Cypher，
Graph RAG 就算圖建得再好也查不出東西，技術路線要換。

先前用 llama3.1 + 純 schema（沒有範例）測四題，結果是 0/4 可用：
  - 硬接無關的 join
  - 幻覺出資料裡沒有的 year: 2022
  - 引用未定義變數
  - 用了 Cypher 根本沒有的 GROUP BY / HAVING（那是 SQL）

這支腳本測兩個標準解法有沒有救：加 few-shot 範例、換更強的模型。

使用方式：
    uv run python ep5_graph_rag/spike_cypher.py
"""

import re
import sys

from langchain_ollama import ChatOllama

MODELS = ["llama3.1-extract", "qwen3:8b"]

SCHEMA = """節點：(:Disease {name}) (:County {name}) (:Country {name})
關係：(:Disease)-[:INCIDENCE {year, rate, rank}]->(:County)
      (:Disease)-[:IMPORTED_FROM {cases}]->(:Country)
註：year 一律是民國年 113。rank 1=居冠、2=居次、3=第三。"""

FEWSHOT = """範例1
問題：哪些疾病在彰化縣的發生率排名第一？
Cypher：MATCH (d:Disease)-[i:INCIDENCE]->(c:County {name:'彰化縣'}) WHERE i.rank = 1 RETURN d.name

範例2
問題：登革熱境外移入最多的國家是哪一國？
Cypher：MATCH (d:Disease {name:'登革熱'})-[r:IMPORTED_FROM]->(x:Country) RETURN x.name ORDER BY r.cases DESC LIMIT 1

範例3
問題：哪個縣市是最多疾病的發生率前三名？
Cypher：MATCH (d:Disease)-[i:INCIDENCE]->(c:County) WHERE i.rank <= 3 WITH c.name AS county, count(DISTINCT d) AS n RETURN county, n ORDER BY n DESC LIMIT 1"""

QUESTIONS = [
    "哪些傳染病的發生率冠軍縣市是高雄市？",
    "臺東縣在哪些疾病的發生率排名第一？",
    "境外移入以印尼為主的疾病有哪些？",
    "有哪些縣市同時是兩種以上疾病的發生率前三名？",
]

# 靜態檢查：抓最常見的幾種生成錯誤，不用真的連 Neo4j 就能篩掉一大半
SQL_ONLY = re.compile(r"\b(GROUP BY|HAVING|SELECT|FROM\s+\w+\s+WHERE)\b", re.I)
FAKE_YEAR = re.compile(r"year\s*:\s*(19|20)\d{2}")


def clean(text: str) -> str:
    """去掉 qwen3 的 <think> 區塊與 markdown 圍欄。"""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:cypher)?|```", "", text)
    return " ".join(text.split())


def check(cypher: str) -> list[str]:
    problems = []
    if SQL_ONLY.search(cypher):
        problems.append("用了 SQL 語法（Cypher 沒有 GROUP BY / HAVING）")
    if FAKE_YEAR.search(cypher):
        problems.append("幻覺西元年（資料是民國 113）")
    if "MATCH" not in cypher.upper():
        problems.append("沒有 MATCH")
    if cypher.count("(") != cypher.count(")"):
        problems.append("括號不對稱")
    return problems


def main():
    for model in MODELS:
        print("=" * 70)
        print(f"模型：{model}")
        print("=" * 70)
        llm = ChatOllama(model=model, temperature=0)
        ok = 0
        for q in QUESTIONS:
            prompt = (
                "你是 Neo4j Cypher 專家。只輸出一句 Cypher，不要解釋、不要 markdown。\n\n"
                f"{SCHEMA}\n\n{FEWSHOT}\n\n問題：{q}\nCypher："
            )
            try:
                cypher = clean(llm.invoke(prompt).content)
            except Exception as exc:
                print(f"  {q}\n    呼叫失敗：{type(exc).__name__}")
                continue
            problems = check(cypher)
            ok += not problems
            print(f"  {q}")
            print(f"    {cypher[:150]}")
            print(f"    {'✓ 靜態檢查通過' if not problems else '✗ ' + '；'.join(problems)}")
            sys.stdout.flush()
        print(f"\n  {model}：{ok}/{len(QUESTIONS)} 通過靜態檢查\n")


if __name__ == "__main__":
    main()
