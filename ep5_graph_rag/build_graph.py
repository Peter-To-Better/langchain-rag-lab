"""
Ep-6 第 2 步：把抽出來的事實載進 Neo4j。

圖的 schema 很小，只有三種節點兩種關係。這是刻意的：
schema 越小，後面叫 LLM 生 Cypher 時它越不會亂接關係。

    (:Disease {name})
    (:County  {name})
    (:Country {name})

    (:Disease)-[:INCIDENCE {year, rate, rank}]->(:County)
    (:Disease)-[:IMPORTED_FROM {cases}]->(:Country)

先跑起 Neo4j：
    docker run -d --name ep6-neo4j -p 7474:7474 -p 7687:7687 \\
      -e NEO4J_AUTH=neo4j/graphrag123 neo4j:5

使用方式：
    uv run python ep5_graph_rag/extract_all.py     # 先產出 facts
    uv run python ep5_graph_rag/build_graph.py
"""

import argparse
import json
from pathlib import Path

from neo4j import GraphDatabase

FACTS = Path(__file__).parent / "facts" / "all_diseases.json"
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "graphrag123")

SCHEMA_CYPHER = """
CREATE CONSTRAINT disease_name IF NOT EXISTS FOR (d:Disease) REQUIRE d.name IS UNIQUE;
CREATE CONSTRAINT county_name  IF NOT EXISTS FOR (c:County)  REQUIRE c.name IS UNIQUE;
CREATE CONSTRAINT country_name IF NOT EXISTS FOR (x:Country) REQUIRE x.name IS UNIQUE;
"""


def load(session, facts: list[dict]) -> dict:
    session.run("MATCH (n) DETACH DELETE n")
    for stmt in SCHEMA_CYPHER.strip().split(";"):
        if stmt.strip():
            session.run(stmt)

    counts = {"disease": 0, "incidence": 0, "imported": 0}
    for item in facts:
        session.run(
            "MERGE (d:Disease {name: $name}) "
            "SET d.year = $year, d.total_cases = $total, "
            "    d.male_cases = $male, d.female_cases = $female",
            name=item["disease"], year=item["year"], total=item["total_cases"],
            male=item["male_cases"], female=item["female_cases"],
        )
        counts["disease"] += 1

        for r in item["incidence_ranking"]:
            session.run(
                "MATCH (d:Disease {name: $disease}) "
                "MERGE (c:County {name: $county}) "
                "MERGE (d)-[i:INCIDENCE {year: $year}]->(c) "
                "SET i.rate = $rate, i.rank = $rank",
                disease=item["disease"], county=r["county"],
                year=item["year"], rate=r["rate"], rank=r["rank"],
            )
            counts["incidence"] += 1

        for s in item["imported_sources"]:
            session.run(
                "MATCH (d:Disease {name: $disease}) "
                "MERGE (x:Country {name: $country}) "
                "MERGE (d)-[r:IMPORTED_FROM]->(x) SET r.cases = $cases",
                disease=item["disease"], country=s["country"], cases=s["cases"],
            )
            counts["imported"] += 1

    return counts


def main():
    parser = argparse.ArgumentParser(description="把事實載進 Neo4j（Ep-6）")
    parser.add_argument("--uri", default=URI)
    args = parser.parse_args()

    if not FACTS.exists():
        print(f"找不到 {FACTS}，請先跑 extract_all.py")
        return

    facts = json.loads(FACTS.read_text())
    driver = GraphDatabase.driver(args.uri, auth=AUTH)

    with driver.session() as session:
        counts = load(session, facts)
        print(f"載入完成：{counts['disease']} 種疾病、"
              f"{counts['incidence']} 條發生率關係、{counts['imported']} 條境外移入關係")

        stats = session.run(
            "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY n DESC"
        ).data()
        print("\n節點統計：")
        for row in stats:
            print(f"  {row['label']:10s} {row['n']}")

        print("\n驗證查詢：臺東縣是哪些疾病的發生率冠軍？")
        rows = session.run(
            "MATCH (d:Disease)-[i:INCIDENCE]->(c:County {name:'臺東縣'}) "
            "WHERE i.rank = 1 RETURN d.name AS disease, i.rate AS rate ORDER BY i.rate DESC"
        ).data()
        for row in rows:
            print(f"  {row['disease']}（{row['rate']}）")

    driver.close()


if __name__ == "__main__":
    main()
