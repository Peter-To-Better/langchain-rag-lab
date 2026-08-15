"""
把 evaluate.py 產出的 results/*.json 整理成可讀的對照表（順便產出文章要用的 Markdown）。

使用方式：
    uv run python ep4_evaluation/report.py            # 終端機表格
    uv run python ep4_evaluation/report.py --markdown # Markdown 表格
"""

import argparse
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"

# 想要的顯示順序：從最陽春到 Ep-3 最終版
CONFIG_ORDER = [
    "text_k4", "text_k9", "caption_k4", "ctx_k4", "ctx_k9", "ctx_k9_strict",
]
METRICS = ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]
HEADERS = {
    "context_precision": "Ctx Precision",
    "context_recall": "Ctx Recall",
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
}


def load_results() -> list[dict]:
    results = []
    for name in CONFIG_ORDER:
        path = RESULTS_DIR / f"{name}.json"
        if path.exists():
            results.append(json.loads(path.read_text()))
    # 沒排進 CONFIG_ORDER 的也撈進來，才不會默默漏掉
    known = {r["config"] for r in results}
    for path in sorted(RESULTS_DIR.glob("*.json")):
        if path.stem not in known:
            results.append(json.loads(path.read_text()))
    return results


def fmt(value) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "NA"


def print_table(results: list[dict], markdown: bool):
    metrics = [m for m in METRICS
               if any(m in r["aggregate"] for r in results)]

    if markdown:
        print("| 設定 | " + " | ".join(HEADERS[m] for m in metrics) + " |")
        print("|:--|" + ":-:|" * len(metrics))
        for r in results:
            row = " | ".join(fmt(r["aggregate"].get(m)) for m in metrics)
            print(f"| `{r['config']}` | {row} |")
    else:
        print(f"{'設定':<16}" + "".join(f"{HEADERS[m]:>18}" for m in metrics))
        print("-" * (16 + 18 * len(metrics)))
        for r in results:
            row = "".join(f"{fmt(r['aggregate'].get(m)):>18}" for m in metrics)
            print(f"{r['config']:<16}{row}")

    # 有多少格是裁判掛掉導致的 NA，要老實講出來。
    # 注意只計算「有跑但失敗」的格子：用 --metrics 跑部分指標時，
    # 沒跑到的指標根本不會出現在 scores 裡，那不算失敗。
    total = sum(1 for r in results for s in r["per_sample"]
                for m in metrics if m in s["scores"])
    failed = sum(1 for r in results for s in r["per_sample"]
                 for m in metrics if m in s["scores"] and s["scores"][m] is None)
    if failed:
        pct = failed / total * 100 if total else 0
        print(f"\n註：{total} 格分數中有 {failed} 格（{pct:.1f}%）因為本地裁判"
              f"產不出合法結構化輸出而失敗，已從平均中排除。")


def print_per_question(results: list[dict], metric: str):
    """單一指標的逐題對照，用來看『哪一題把平均拉掉了』。"""
    if not results:
        return
    ids = [s["id"] for s in results[0]["per_sample"]]
    print(f"\n逐題對照：{HEADERS.get(metric, metric)}")
    print(f"{'設定':<16}" + "".join(f"{i.split('_')[0]:>8}" for i in ids))
    print("-" * (16 + 8 * len(ids)))
    for r in results:
        row = ""
        for s in r["per_sample"]:
            v = s["scores"].get(metric)
            row += f"{v:>8.2f}" if v is not None else f"{'NA':>8}"
        print(f"{r['config']:<16}{row}")


def print_correlation(results: list[dict]):
    """
    把 RAGAS 分數跟人工判定（graded.json）擺在一起，看「指標本身準不準」。

    對每個指標，分別算「人工判定答對」與「人工判定答錯」兩群的平均分。
    兩群拉得越開，代表這個指標越能反映真實品質；
    如果兩群幾乎一樣，那這個指標在你的語料上就是雜訊。
    """
    graded_path = Path(__file__).parent / "graded.json"
    if not graded_path.exists():
        print(f"\n（找不到 {graded_path.name}，跳過人工判定對照）")
        return

    graded = json.loads(graded_path.read_text())

    print(f"\n{'=' * 78}")
    print("指標 vs 人工判定：這個指標分得開「答對」與「答錯」嗎？")
    print(f"{'=' * 78}")
    print(f"{'指標':<20}{'答對均分':>12}{'答錯均分':>12}{'差距':>10}{'樣本':>12}")
    print("-" * 78)

    for metric in METRICS:
        right, wrong = [], []
        for r in results:
            marks = graded.get(r["config"])
            if not marks:
                continue
            for s in r["per_sample"]:
                v = s["scores"].get(metric)
                if v is None or s["id"] not in marks:
                    continue
                (right if marks[s["id"]] else wrong).append(v)

        if not right or not wrong:
            continue
        r_avg, w_avg = sum(right) / len(right), sum(wrong) / len(wrong)
        print(f"{HEADERS[metric]:<20}{r_avg:>12.3f}{w_avg:>12.3f}"
              f"{r_avg - w_avg:>10.3f}{f'{len(right)}/{len(wrong)}':>12}")

    print("\n差距越大 = 這個指標越能反映真實品質。差距接近 0 的指標，在這份語料上不可信。")


def main():
    parser = argparse.ArgumentParser(description="整理 RAGAS 評估結果（Ep-4）")
    parser.add_argument("--markdown", action="store_true", help="輸出 Markdown 表格")
    parser.add_argument("--per-question", metavar="METRIC", choices=METRICS,
                        help="加印某個指標的逐題對照")
    parser.add_argument("--correlate", action="store_true",
                        help="跟 graded.json 的人工判定對照，看指標本身準不準")
    args = parser.parse_args()

    results = load_results()
    if not results:
        print(f"找不到任何結果，請先跑 evaluate.py（預期位置：{RESULTS_DIR}）")
        return

    print(f"已載入 {len(results)} 個設定的結果\n")
    print_table(results, args.markdown)

    if args.per_question:
        print_per_question(results, args.per_question)

    if args.correlate:
        print_correlation(results)


if __name__ == "__main__":
    main()
