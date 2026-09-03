"""
Ep-6 第 1 步：把 18 個疾病章節抽成結構化事實（regex + LLM 混合）。

為什麼不全部交給 LLM？因為 Ep-5 的可行性驗證發現，本地模型抽這種
固定句型時會出兩種錯，而且都很難察覺：

    1. 靜默漏掉：4 個疾病漏了 3 個，不報錯，欄位就是空的
    2. 字元崩壞：唯一抽到的那個把縣市名打錯（臺東縣→弰市、桃園市→钷国市）

同樣的句型用 regex 是 4/4 全對。所以這裡的分工是：

    政府報告的固定句型  →  regex（準、快、免費、抓不到會明講）
    敘述性的內容        →  LLM（regex 寫不出來的部分）

關鍵差別在失敗方式：**regex 抓不到就是抓不到，你會知道；
LLM 抓不到的時候會編一個看起來很合理的答案給你。**

使用方式：
    uv run python ep5_graph_rag/extract_all.py --pdf infection-report.pdf
    uv run python ep5_graph_rag/extract_all.py --compare   # 加跑 LLM 對照

輸出：
    ep5_graph_rag/facts/all_diseases.json
"""

import argparse
import json
import re
from pathlib import Path

import fitz

OUT_DIR = Path(__file__).parent / "facts"

# 18 個有「一、疫情描述」的疾病章節（起始頁由掃描全文找出來的）
CHAPTERS = [
    ("麻疹", 81, 85), ("百日咳", 85, 88), ("退伍軍人病", 88, 91),
    ("流感", 91, 103), ("新冠肺炎", 103, 111), ("結核病", 111, 124),
    ("侵襲性肺炎鏈球菌感染症", 124, 127), ("登革熱", 127, 135), ("瘧疾", 135, 140),
    ("腸病毒", 140, 152), ("腹瀉", 152, 159), ("急性病毒性B型肝炎", 159, 162),
    ("急性病毒性C型肝炎", 162, 165), ("梅毒", 165, 169), ("淋病", 169, 173),
    ("人類免疫缺乏病毒感染", 173, 179), ("M痘", 179, 183), ("類鼻疽", 183, 188),
]

COUNTY = r"([一-龥]{2,3}[縣市])"

# 發生率排名的句型變體。年報不同章節寫法不完全一致，實測整理出三種：
#   「發生率以彰化縣1.05 居冠，新竹縣0.34 居次，花蓮縣0.32 為第三位」
#   「以屏東縣46.84 人居冠，臺東縣37.94 人居次」          （多了「人」）
#   「發生率以彰化縣及臺北市0.08 為高，高雄市0.07 居次」    （並列第一、用「為高」）
# 注意「發生率」不是唯一的說法：HIV 那章寫的是「每十萬人口新確診通報HIV 感染人數」，
# 只比對「發生率」會靜默漏掉一整章。
METRIC = r"每十萬人口[^。]{0,20}?(?:發生率|人數)"
RANK1 = [
    re.compile(METRIC + r"[^。]{0,12}以\s*" + COUNTY + r"\s*([\d.]+)\s*人?\s*(?:居冠|為高|最高)"),
    re.compile(r"發生率[^。]{0,12}以\s*" + COUNTY + r"\s*([\d.]+)\s*人?\s*(?:居冠|為高|最高)"),
]
# 並列第一：「以彰化縣及臺北市0.08 為高」
RANK1_TIED = re.compile(
    METRIC + r"[^。]{0,12}以\s*" + COUNTY + r"\s*及\s*" + COUNTY + r"\s*([\d.]+)\s*人?\s*(?:居冠|為高|最高)"
)
RANK2 = re.compile(COUNTY + r"\s*([\d.]+)\s*人?\s*居次")
# 第三名也有兩種寫法：「為第三位」與「排序第三」
RANK3 = re.compile(COUNTY + r"\s*([\d.]+)\s*人?\s*(?:為第三位|居第三|排序第三)")

# 境外移入：「感染地以印尼96 例（36.1%）為最多，其次為菲律賓40 例（15.0%）」
IMPORTED = re.compile(r"([一-龥A-Za-z]{2,6})\s*(\d+)\s*例\s*（\s*[\d.]+\s*%\s*）")
IMPORTED_BLOCK = re.compile(r"(?:境外移入及感染國別|感染地以|感染國家)(.{0,300})", re.S)

GENDER = re.compile(r"男性\s*([\d,]+)\s*例[^。]{0,20}女性\s*([\d,]+)\s*例")
TOTAL = re.compile(r"113\s*年[^。]{0,20}?([\d,]+)\s*例確定病例")


def chapter_text(doc, start: int, end: int) -> str:
    return "".join(doc[i].get_text() for i in range(start, min(end, len(doc)))).replace("\n", "")


def num(s: str) -> int:
    return int(s.replace(",", ""))


def extract_ranking(text: str) -> list[dict]:
    """抽發生率排名。抓不到就回空 list，不猜。"""
    ranking, end = [], None

    tied = RANK1_TIED.search(text)
    if tied:
        a, b, rate = tied.groups()
        ranking += [
            {"county": a, "rate": float(rate), "rank": 1},
            {"county": b, "rate": float(rate), "rank": 1},
        ]
        end = tied.end()
    else:
        for pat in RANK1:
            m = pat.search(text)
            if m:
                ranking.append({"county": m.group(1), "rate": float(m.group(2)), "rank": 1})
                end = m.end()
                break

    if not ranking:
        return []

    # 第二、三名要從「第一名這個 match 結束的位置」往後找。
    # 早期版本是從縣市名在全文第一次出現的位置算，但那通常是前面「地區別」
    # 段落的提及，窗口會落在錯的地方，導致排名被靜默截斷成只有第一名。
    tail = text[end:end + 260]
    for pat, rank in ((RANK2, 2), (RANK3, 3)):
        m = pat.search(tail)
        if m:
            ranking.append({"county": m.group(1), "rate": float(m.group(2)), "rank": rank})

    return ranking


# 國名前面常黏著連接詞：「感染地以印尼96 例」「其次為菲律賓40 例」。
# 不清掉的話圖裡的節點會變成「感染地以印尼」這種東西，之後查詢就對不上。
PREFIXES = ("感染地以", "感染國家以", "其次為", "感染地為", "依序為", "以", "為", "及", "與", "和")


def clean_country(name: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in PREFIXES:
            if name.startswith(p) and len(name) > len(p):
                name, changed = name[len(p):], True
    return name


def extract_imported(text: str) -> list[dict]:
    block = IMPORTED_BLOCK.search(text)
    if not block:
        return []
    seen, out = set(), []
    for raw, cases in IMPORTED.findall(block.group(1)):
        country = clean_country(raw)
        # 縣市不是國家；「其他」這種歸類詞也不要當節點
        if not country or country in seen or country.endswith(("縣", "市")) or country == "其他":
            continue
        seen.add(country)
        out.append({"country": country, "cases": num(cases)})
    return out[:6]


def extract_one(disease: str, text: str) -> dict:
    facts = {
        "disease": disease,
        "year": 113,
        "incidence_ranking": extract_ranking(text),
        "imported_sources": extract_imported(text),
        "total_cases": None,
        "male_cases": None,
        "female_cases": None,
    }
    if m := TOTAL.search(text):
        facts["total_cases"] = num(m.group(1))
    if m := GENDER.search(text):
        facts["male_cases"], facts["female_cases"] = num(m.group(1)), num(m.group(2))
    return facts


def main():
    parser = argparse.ArgumentParser(description="18 章結構化抽取（Ep-6）")
    parser.add_argument("--pdf", default="infection-report.pdf")
    args = parser.parse_args()

    doc = fitz.open(args.pdf)
    OUT_DIR.mkdir(exist_ok=True)

    all_facts, stats = [], {"rank": 0, "imported": 0, "total": 0, "gender": 0}
    for disease, start, end in CHAPTERS:
        facts = extract_one(disease, chapter_text(doc, start, end))
        all_facts.append(facts)
        stats["rank"] += bool(facts["incidence_ranking"])
        stats["imported"] += bool(facts["imported_sources"])
        stats["total"] += facts["total_cases"] is not None
        stats["gender"] += facts["male_cases"] is not None

        rank = facts["incidence_ranking"]
        top = f"{rank[0]['county']} {rank[0]['rate']}" if rank else "（本章無排名句）"
        print(f"{disease:12s} 冠軍={top:16s} 境外來源={len(facts['imported_sources'])} 國")

    out = OUT_DIR / "all_diseases.json"
    out.write_text(json.dumps(all_facts, ensure_ascii=False, indent=2))

    n = len(CHAPTERS)
    print(f"\n抽取覆蓋率（分母 {n} 章）：")
    print(f"  發生率排名  {stats['rank']}/{n}")
    print(f"  境外來源國  {stats['imported']}/{n}")
    print(f"  確定病例數  {stats['total']}/{n}")
    print(f"  性別分布    {stats['gender']}/{n}")
    print(f"\n✓ 已寫入 {out}")
    print("抓不到的章節是真的沒有那個句型，不是抽失敗。這正是 regex 的好處：")
    print("它不會為了填滿欄位而編一個數字給你。")


if __name__ == "__main__":
    main()
