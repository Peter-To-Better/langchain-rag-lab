"""
Ep-4 第二步：用 RAGAS 對 collect.py 收集到的資料集打分數。

裁判模型全部跑本地 Ollama，不需要 OpenAI API key。

使用方式：
    # 評估單一設定
    uv run python ep4_evaluation/evaluate.py --config ctx_k9

    # 評估全部設定並印出對照表（很慢，本地裁判每題每指標都要呼叫好幾次 LLM）
    uv run python ep4_evaluation/evaluate.py --all

    # 只跑部分指標，先確認流程跑得通
    uv run python ep4_evaluation/evaluate.py --config ctx_k9 --metrics faithfulness

四個指標在問什麼：
    Context Precision  撈回的資料，有用的比例高嗎？（雜訊多 = 低）
    Context Recall     該撈到的有撈到嗎？（漏掉 = 低）
    Faithfulness       回答有根據嗎？（幻覺 = 低）
    Answer Relevancy   回答有切題嗎？（答非所問 = 低）

前兩個評「檢索」，後兩個評「生成」——RAG 答錯要先分清楚是哪一段出問題。

────────────────────────────────────────────────────────────────────
兩個環境坑（照 RAGAS 官方文件寫會踩到，Ep-4 文章有詳述）
────────────────────────────────────────────────────────────────────
1. `import ragas` 會直接 ModuleNotFoundError
   ragas 無條件載入 langchain_community.chat_models.vertexai，
   但這個子模組在 langchain-community >= 0.4 已經被移走。
   下面的 stub 就是繞過它——我們全程用 Ollama，根本用不到 VertexAI。

2. 新版指標不吃 LangchainLLMWrapper
   官方的 DeprecationWarning 叫你從 ragas.metrics 改用 ragas.metrics.collections，
   但 collections 裡的指標要的是 InstructorBaseRagasLLM，
   而不是舊版那個 LangchainLLMWrapper(ChatOllama(...))。
   Ollama 使用者得改走它的 OpenAI 相容端點（:11434/v1）+ llm_factory，
   也就是下面 build_judges() 的寫法。
"""

import argparse
import asyncio
import json
import sys
import types
import warnings
from pathlib import Path

# ── 坑 1 的繞法：必須在 import ragas 之前塞好 ──────────────────────
if "langchain_community.chat_models.vertexai" not in sys.modules:
    _stub = types.ModuleType("langchain_community.chat_models.vertexai")
    _stub.ChatVertexAI = type("ChatVertexAI", (), {})
    sys.modules["langchain_community.chat_models.vertexai"] = _stub

from openai import AsyncOpenAI  # noqa: E402
from ragas.embeddings import embedding_factory  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics.collections import (  # noqa: E402
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

warnings.filterwarnings("ignore")

OLLAMA_BASE_URL = "http://localhost:11434/v1"

# 坑 3：裁判模型的 context window 會爆掉
# RAGAS 的裁判 prompt 會把「檢索到的每一個 chunk」整包塞進去。top_k=9 的中文語料
# 大概 3,200 字元，加上 RAGAS 自己的指令與範例，輕鬆超過 llama3.1 在 Ollama 的
# 預設 4096 context——症狀不是報錯，是評估「卡住不動」，非常難查。
#
# 而且透過 OpenAI 相容端點傳 extra_body={"options": {"num_ctx": 8192}} 沒有用，
# 會被靜默忽略（用 `ollama ps` 看 CONTEXT 欄位還是 4096）。
# 可靠的做法是另外建一個放大 context 的裁判模型：
#     ollama create llama3.1-judge -f ep4_evaluation/Modelfile.judge
JUDGE_MODEL = "llama3.1-judge"
EMBED_MODEL = "nomic-embed-text"

COLLECTED_DIR = Path(__file__).parent / "collected"
RESULTS_DIR = Path(__file__).parent / "results"

# 印在進度行的短名稱（context_precision / context_recall 前四個字一樣，不能直接截斷）
SHORT = {
    "context_precision": "precision",
    "context_recall": "recall",
    "faithfulness": "faith",
    "answer_relevancy": "relevancy",
}

# 每個指標需要哪些欄位，決定了 ascore() 要傳什麼
METRIC_INPUTS = {
    "context_precision": ("user_input", "retrieved_contexts", "reference"),
    "context_recall": ("user_input", "retrieved_contexts", "reference"),
    "faithfulness": ("user_input", "response", "retrieved_contexts"),
    "answer_relevancy": ("user_input", "response"),
}


def build_judges(metric_names: list[str]) -> dict:
    """建立本地 Ollama 裁判。走 OpenAI 相容端點，見檔案開頭的坑 2。"""
    client = AsyncOpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    llm = llm_factory(JUDGE_MODEL, provider="openai", client=client)

    metrics = {}
    if "context_precision" in metric_names:
        metrics["context_precision"] = ContextPrecisionWithReference(llm=llm)
    if "context_recall" in metric_names:
        metrics["context_recall"] = ContextRecall(llm=llm)
    if "faithfulness" in metric_names:
        metrics["faithfulness"] = Faithfulness(llm=llm)
    if "answer_relevancy" in metric_names:
        embeddings = embedding_factory(
            "openai", model=EMBED_MODEL, client=client, interface="modern"
        )
        metrics["answer_relevancy"] = AnswerRelevancy(llm=llm, embeddings=embeddings)
    return metrics


async def score_sample(sample: dict, metrics: dict) -> dict:
    """對單一筆樣本跑所有指標。裁判掛掉就記 None，不讓整批評估中斷。"""
    scores = {}
    for name, metric in metrics.items():
        kwargs = {k: sample[k] for k in METRIC_INPUTS[name]}
        try:
            result = await metric.ascore(**kwargs)
            scores[name] = float(result.value)
        except Exception as exc:  # 本地小模型當裁判偶爾會產不出合法結構
            print(f"      ⚠ {name} 評分失敗：{type(exc).__name__}")
            scores[name] = None
    return scores


async def evaluate_config(config: str, metric_names: list[str]) -> dict:
    path = COLLECTED_DIR / f"{config}.json"
    if not path.exists():
        print(f"錯誤：找不到 {path}，請先跑 collect.py")
        sys.exit(1)

    samples = json.loads(path.read_text())
    metrics = build_judges(metric_names)

    print(f"\n{'=' * 62}")
    print(f"評估設定：{config}（{len(samples)} 題 × {len(metrics)} 指標）")
    print(f"{'=' * 62}")

    per_sample = []
    for i, sample in enumerate(samples, 1):
        print(f"  [{i}/{len(samples)}] {sample['_id']} ({sample['_source']})")
        scores = await score_sample(sample, metrics)
        printable = "  ".join(
            f"{SHORT[k]}={v:.2f}" if v is not None else f"{SHORT[k]}=NA"
            for k, v in scores.items()
        )
        print(f"      {printable}")
        per_sample.append({
            "id": sample["_id"],
            "source": sample["_source"],
            "question": sample["user_input"],
            "response": sample["response"],
            "scores": scores,
        })

    aggregate = {}
    for name in metrics:
        values = [s["scores"][name] for s in per_sample
                  if s["scores"][name] is not None]
        aggregate[name] = sum(values) / len(values) if values else None

    result = {"config": config, "aggregate": aggregate, "per_sample": per_sample}

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{config}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\n  ✓ 已寫入 {out}")

    return result


def print_comparison(results: list[dict], metric_names: list[str]):
    print(f"\n{'=' * 78}")
    print("各設定對照表（分數 0~1，越高越好）")
    print(f"{'=' * 78}")

    header = f"{'設定':<16}" + "".join(f"{m[:18]:>16}" for m in metric_names)
    print(header)
    print("-" * 78)
    for r in results:
        row = f"{r['config']:<16}"
        for m in metric_names:
            v = r["aggregate"].get(m)
            row += f"{v:>16.3f}" if v is not None else f"{'NA':>16}"
        print(row)

    # 分層看：answer 在文字裡 vs 只在圖片裡的題目，表現差多少
    print(f"\n{'-' * 78}")
    print("依「答案在哪裡」分層（Context Recall）")
    print("-" * 78)
    sources = ["text", "image", "both"]
    print(f"{'設定':<16}" + "".join(f"{s:>16}" for s in sources))
    for r in results:
        row = f"{r['config']:<16}"
        for src in sources:
            vals = [s["scores"].get("context_recall") for s in r["per_sample"]
                    if s["source"] == src and s["scores"].get("context_recall") is not None]
            row += f"{sum(vals) / len(vals):>16.3f}" if vals else f"{'NA':>16}"
        print(row)


async def main_async(args):
    metric_names = args.metrics or list(METRIC_INPUTS)

    if args.all:
        configs = sorted(p.stem for p in COLLECTED_DIR.glob("*.json")
                         if p.stem != "captions")
    else:
        configs = [args.config]

    print(f"裁判模型：{JUDGE_MODEL}（本地 Ollama）")
    print(f"要評估的設定：{', '.join(configs)}")
    print("本地裁判很慢，每題每指標都要呼叫好幾次 LLM，請耐心等候。")

    results = []
    for config in configs:
        results.append(await evaluate_config(config, metric_names))

    if len(results) > 1:
        print_comparison(results, metric_names)


def main():
    parser = argparse.ArgumentParser(description="RAGAS 評估（Ep-4）")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="要評估的設定名稱（見 collect.py）")
    group.add_argument("--all", action="store_true", help="評估 collected/ 下全部設定")
    parser.add_argument("--metrics", nargs="*", choices=list(METRIC_INPUTS),
                        help="只跑指定指標，預設四個全跑")
    args = parser.parse_args()

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
