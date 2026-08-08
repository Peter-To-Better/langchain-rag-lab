"""
Ep-4：用 RAGAS 評估 RAG 系統品質
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-4

完全用本地 Ollama 當裁判，不需要 OpenAI API。

使用方式：
    # 用內建範例資料集
    uv run python ep4_evaluation/evaluate.py

    # 用自訂資料集（JSON 格式，欄位同 sample_dataset.json）
    uv run python ep4_evaluation/evaluate.py --dataset my_data.json

資料集欄位說明：
    user_input:         使用者的問題
    retrieved_contexts: RAG 撈回的 chunk 清單（list[str]）
    response:           RAG 生成的回答
    reference:          你準備的標準答案（ground truth）

指標說明：
    Context Precision  → 撈回的資料，有用的比例高嗎？（雜訊多 = 低）
    Context Recall     → 應該撈到的有撈到嗎？（漏掉 = 低）
    Faithfulness       → 回答有根據嗎？（幻覺 = 低）
    Answer Relevancy   → 回答有切題嗎？（答非所問 = 低）

預備：
    ollama pull llama3.1
    ollama pull nomic-embed-text
"""

import argparse
import json
import sys
import types
from pathlib import Path

# ragas 目前所有版本都會在 import 時無條件載入
# langchain_community.chat_models.vertexai，但這個子模組在
# langchain-community >= 0.4 已經被移除（搬去 langchain-google-vertexai）。
# 我們全程用 Ollama、用不到 VertexAI，直接塞一個空模組讓 import 過關，
# 不用為了這行沒用到的 import 把 langchain-community 釘死在舊版。
if "langchain_community.chat_models.vertexai" not in sys.modules:
    _vertexai_stub = types.ModuleType("langchain_community.chat_models.vertexai")
    _vertexai_stub.ChatVertexAI = type("ChatVertexAI", (), {})
    sys.modules["langchain_community.chat_models.vertexai"] = _vertexai_stub

from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

EVAL_MODEL = "llama3.1"
EMBED_MODEL = "nomic-embed-text"
SAMPLE_DATASET_PATH = Path(__file__).parent / "sample_dataset.json"


def get_evaluators():
    # 本地 Ollama 當裁判，品質稍低但免費
    # 生產環境建議換成 Claude 或 GPT-4o-mini 以獲得更穩定的評分
    evaluator_llm = LangchainLLMWrapper(
        ChatOllama(model=EVAL_MODEL, temperature=0)
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(model=EMBED_MODEL)
    )
    return evaluator_llm, evaluator_embeddings


def print_diagnosis(scores: dict):
    print("\n=== 診斷建議 ===")
    has_issue = False

    if scores.get("context_recall", 1) < 0.8:
        print("  ⚠ Context Recall 偏低 → 檢索漏掉關鍵資料")
        print("    修法：調整分割策略、加入混合檢索（參考 Ep-2 ep2_advanced_retrieval/03_hybrid_search.py）")
        has_issue = True

    if scores.get("context_precision", 1) < 0.8:
        print("  ⚠ Context Precision 偏低 → 撈回太多雜訊")
        print("    修法：加入重排序（參考 Ep-2 ep2_advanced_retrieval/05_reranking.py）")
        has_issue = True

    if scores.get("faithfulness", 1) < 0.8:
        print("  ⚠ Faithfulness 偏低 → LLM 產生幻覺")
        print("    修法：加強 prompt guardrail、確認檢索內容是否充足")
        has_issue = True

    if scores.get("answer_relevancy", 1) < 0.8:
        print("  ⚠ Answer Relevancy 偏低 → 回答答非所問")
        print("    修法：改善 prompt 設計或換用更好的生成模型")
        has_issue = True

    if not has_issue:
        print("  ✓ 各項指標均達標，系統品質良好！")


def run_evaluation(dataset_items: list[dict]) -> dict:
    dataset = EvaluationDataset.from_list(dataset_items)
    evaluator_llm, evaluator_embeddings = get_evaluators()

    return evaluate(
        dataset=dataset,
        metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )


def main():
    parser = argparse.ArgumentParser(description="RAGAS RAG 評估（Ep-4）")
    parser.add_argument("--dataset", help="評估資料集 JSON 路徑（可選）")
    args = parser.parse_args()

    if args.dataset:
        with open(args.dataset) as f:
            dataset_items = json.load(f)
        print(f"載入資料集：{args.dataset}（{len(dataset_items)} 筆）\n")
    else:
        with open(SAMPLE_DATASET_PATH) as f:
            dataset_items = json.load(f)
        print(f"使用範例資料集（{len(dataset_items)} 筆）")
        print("提示：真實評估建議準備 10–20 筆含 reference 的問題\n")

    print("開始評估（本地 Ollama 跑評估較慢，請耐心等候）...")
    result = run_evaluation(dataset_items)

    # result.scores 是「每一筆樣本」的分數（list[dict]），
    # 新版 ragas 不再提供聚合過的 dict-like 介面，取平均自己算。
    scores = {}
    for per_sample in result.scores:
        for metric, value in per_sample.items():
            scores.setdefault(metric, []).append(value)
    scores = {metric: sum(values) / len(values) for metric, values in scores.items()}

    print("\n=== 評估結果（各指標平均）===")
    for metric, score in scores.items():
        print(f"  {metric:25s}: {score:.3f}")

    print_diagnosis(scores)


if __name__ == "__main__":
    main()
