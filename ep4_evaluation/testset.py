"""
Ep-4 評估測試集：疾管署《傳染病統計暨監視年報－113年》麻疹章節

所有 reference（標準答案）都是人工從 measles-chapter.pdf 逐字核對出來的，
不是拿模型輸出當標準答案——那會變成循環論證（模型自己改自己的考卷）。

`source` 欄位標示這題的答案在原始文件的哪裡，用來做分層分析：
    text   → 答案是頁面上的文字，純文字 RAG 就該答得出來
    image  → 答案只存在於圖表裡，文字完全沒寫，非得靠圖片轉述不可
    both   → 文字和圖表都有寫

實測發現：8 題裡只有 1 題是 image-only。這代表 Ep-3 的多模態架構
在這份語料上，真正「不可取代」的場合比想像中少——這件事本身值得寫進文章。
"""

TESTSET = [
    {
        "id": "q1_rate_top_county",
        "question": "113年麻疹確定病例發生率最高的縣市是哪裡？",
        "reference": (
            "每十萬人口確定病例發生率以彰化縣 1.05 居冠，"
            "新竹縣 0.34 居次，花蓮縣 0.32 為第三位。"
        ),
        "source": "text",
        "note": "Ep-3 的主線問題。答案是第 0 頁的純文字，不是地圖圖片。",
    },
    {
        "id": "q2_peak_year",
        "question": "104年至113年之間，哪一年的麻疹確定病例數最多？有多少例？",
        "reference": "108年最多，有141例。",
        "source": "image",
        "note": "唯一只能靠圖二（p2_0 趨勢圖）回答的題目，章節文字完全沒有提到歷年數據。",
    },
    {
        "id": "q3_gender",
        "question": "113年麻疹確定病例的男女性別分布為何？",
        "reference": (
            "男性 20 例（62.5%），女性 12 例（37.5%），男女性比為 1.7：1.0。"
        ),
        "source": "text",
    },
    {
        "id": "q4_age_group",
        "question": "113年麻疹確定病例以哪個年齡層最多？",
        "reference": (
            "以 25-39 歲 22 例為多，其次依序為 40-64 歲 8 例，15-24 歲 2 例。"
        ),
        "source": "text",
    },
    {
        "id": "q5_peak_month",
        "question": "113年麻疹確定病例哪個月份最多？",
        "reference": (
            "以 12 月 18 例為多，其次依序為 2 月 7 例，3 月 3 例，11 月 2 例，"
            "4 月及 9 月各為 1 例。"
        ),
        "source": "both",
        "note": "文字的「月份別」段落與圖三（p2_1）數據一致。",
    },
    {
        "id": "q6_imported_countries",
        "question": "113年麻疹境外移入病例的感染國家以哪些國家為主？",
        "reference": (
            "境外移入 12 例中，感染地以越南及其他各 3 例（25.0%）為多，"
            "其次為馬來西亞及柬埔寨各 2 例（16.7%），泰國及印度各 1 例（8.3%）。"
        ),
        "source": "text",
    },
    {
        "id": "q7_clusters",
        "question": "113年國內發生幾起麻疹群聚事件？合計多少人受感染？",
        "reference": (
            "113 年國內發生 3 起感染麻疹群聚事件，含指標個案感染人數分別為 "
            "5 人、2 人、20 人，合計 27 人。"
        ),
        "source": "text",
    },
    {
        "id": "q8_total_vs_last_year",
        "question": "113年麻疹確定病例總共幾例？跟112年相比如何？",
        "reference": (
            "113 年累計 32 例確定病例（每十萬人口確定病例發生率 0.14），"
            "較 112 年 2 例確定病例（發生率 0.01）增加。"
        ),
        "source": "both",
        "note": "文字第一段有寫，圖二（p2_0）也看得到 113年=32、112年=2。",
    },
]


def questions() -> list[str]:
    return [item["question"] for item in TESTSET]


def by_source(source: str) -> list[dict]:
    return [item for item in TESTSET if item["source"] == source]


if __name__ == "__main__":
    from collections import Counter

    counts = Counter(item["source"] for item in TESTSET)
    print(f"測試集共 {len(TESTSET)} 題")
    for source, n in sorted(counts.items()):
        print(f"  {source:6s}: {n} 題")
    print()
    for item in TESTSET:
        print(f"[{item['source']:5s}] {item['question']}")
        print(f"         → {item['reference']}")
