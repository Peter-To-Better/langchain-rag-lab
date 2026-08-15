"""
Ep-5 可行性驗證第 1 步：把疾病章節的文字抽成結構化事實。

Graph RAG 跟前四篇最大的差別是：向量 RAG 直接把文字丟去嵌入，
Graph RAG 要先把文字「讀懂」，抽出實體與關係，才建得了圖。
這一步的品質決定整條管線的上限——抽錯了，後面 Cypher 查得再漂亮也是錯的。
（這跟 Ep-4 發現的「statement 拆錯，NLI 全錯」是同一個結構性問題。）

使用方式：
    uv run python ep5_graph_rag/extract.py --pdf infection-report.pdf

輸出：
    ep5_graph_rag/facts/<疾病>.json
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import fitz
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

LLM_MODEL = "llama3.1-extract"  # 16k context，章節長達 8000 字，預設 4096 會靜默抽不到東西
OUT_DIR = Path(__file__).parent / "facts"

# 可行性驗證只跑 4 個疾病，挑的標準是「章節結構差異夠大」：
#   麻疹    小章節、病例數少，Ep-3/Ep-4 已經很熟
#   登革熱  境外移入與本土分開敘述，縣市數最多
#   結核病  沒有逐一列病例數，只給發生率排名，句型跟其他章不同
#   梅毒    性病類，年齡與性別敘述方式又不一樣
CHAPTERS = {
    "麻疹": (81, 85),
    "登革熱": (127, 135),
    "結核病": (111, 124),
    "梅毒": (165, 169),
}


class CountyRate(BaseModel):
    county: str = Field(description="縣市全名，例如「彰化縣」「高雄市」")
    rate: float = Field(description="每十萬人口確定病例發生率")
    rank: int = Field(description="排名，居冠=1、居次=2、第三位=3")


class ImportedSource(BaseModel):
    country: str = Field(description="境外移入的感染國家")
    cases: int = Field(description="該國的病例數")


class DiseaseFacts(BaseModel):
    """一個疾病章節能抽出來的結構化事實。抽不到的欄位就留空，不要猜。"""

    total_cases: int | None = Field(default=None, description="113 年確定病例總數")
    incidence_ranking: list[CountyRate] = Field(
        default_factory=list,
        description="每十萬人口發生率的排名前幾名縣市（居冠/居次/第三位）",
    )
    imported_sources: list[ImportedSource] = Field(
        default_factory=list, description="境外移入的感染國家與病例數"
    )
    top_age_group: str | None = Field(default=None, description="病例數最多的年齡層")
    male_cases: int | None = Field(default=None, description="男性病例數")
    female_cases: int | None = Field(default=None, description="女性病例數")


PROMPT = """你是一個資料抽取助理。以下是台灣疾病管制署年報中「{disease}」的章節內容。

請抽出結構化事實。規則：
1. 只抽文中明確寫出來的數字，**沒寫的就留空，絕對不要推測或計算**。
2. 縣市要用全名（彰化縣、高雄市、臺北市）。
3. 發生率排名看「每十萬人口確定病例發生率以 X 居冠，Y 居次，Z 為第三位」這種句型，
   居冠 rank=1、居次 rank=2、第三位 rank=3。
4. 病例數與發生率是不同的東西，不要混淆：發生率是每十萬人口的比率（通常是小數）。

章節內容：
{text}
"""


def chapter_text(doc, start: int, end: int) -> str:
    return "".join(doc[i].get_text() for i in range(start, min(end, len(doc))))


def extract(disease: str, text: str, llm) -> dict:
    structured = llm.with_structured_output(DiseaseFacts)
    result = structured.invoke(PROMPT.format(disease=disease, text=text))
    return result.model_dump()


def main():
    parser = argparse.ArgumentParser(description="抽取疾病章節的結構化事實（Ep-5）")
    parser.add_argument("--pdf", default="infection-report.pdf")
    parser.add_argument("--diseases", nargs="*", default=list(CHAPTERS))
    args = parser.parse_args()

    doc = fitz.open(args.pdf)
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    OUT_DIR.mkdir(exist_ok=True)

    for disease in args.diseases:
        if disease not in CHAPTERS:
            print(f"跳過未知疾病：{disease}")
            continue
        start, end = CHAPTERS[disease]
        text = chapter_text(doc, start, end)

        started = time.time()
        print(f"抽取 {disease}（p{start}-{end}，{len(text)} 字）...", end="", flush=True)
        try:
            facts = extract(disease, text, llm)
        except Exception as exc:
            print(f" 失敗：{type(exc).__name__}: {exc}")
            continue

        facts["disease"] = disease
        facts["year"] = 113
        (OUT_DIR / f"{disease}.json").write_text(
            json.dumps(facts, ensure_ascii=False, indent=2)
        )
        print(f" {time.time() - started:.0f}s")

    print(f"\n完成，輸出在 {OUT_DIR}")
    print("下一步：人工核對抽出來的數字對不對，抽錯的話後面全部白搭。")


if __name__ == "__main__":
    main()
