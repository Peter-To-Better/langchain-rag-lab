"""
Ep-3 多模態 RAG 完整管線
對應文章：https://peter-to-better.com/posts/langchain-與-llm-學習筆記-ep-3

一個指令跑完整個流程：PDF 拆解 → 視覺轉述 → 建索引 → 問答

使用方式：
    # 建索引並提問
    uv run python ep3_multimodal_rag/pipeline.py --pdf report.pdf --question "第三季營收如何？"

    # 已有索引，只提問
    uv run python ep3_multimodal_rag/pipeline.py --question "第三季營收如何？"

    # 強制重建索引
    uv run python ep3_multimodal_rag/pipeline.py --pdf report.pdf --question "..." --rebuild

預備：
    ollama pull qwen2.5vl:7b      # 圖片轉述
    ollama pull llama3.1          # 文字生成
    ollama pull nomic-embed-text  # 嵌入
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from build_index import CHROMA_DIR, build_index
from query import load_vectorstore, query_rag


def main():
    parser = argparse.ArgumentParser(description="多模態 RAG 管線（Ep-3）")
    parser.add_argument("--pdf", help="PDF 檔案路徑")
    parser.add_argument("--question", required=True, help="查詢問題")
    parser.add_argument("--rebuild", action="store_true", help="強制重新建立索引")
    parser.add_argument("--top-k", type=int, default=4, help="撈回幾筆 chunk（預設 4）")
    args = parser.parse_args()

    need_build = args.rebuild or not Path(CHROMA_DIR).exists()

    if need_build:
        if not args.pdf:
            print("錯誤：第一次建索引需要提供 --pdf 參數")
            sys.exit(1)
        print(f"[1/2] 建立索引：{args.pdf}")
        vectorstore = build_index(args.pdf)
    else:
        print("[1/2] 載入現有索引...")
        vectorstore = load_vectorstore()

    print(f"\n[2/2] 查詢中...")
    print(f"問題：{args.question}\n")
    answer = query_rag(args.question, vectorstore, top_k=args.top_k)
    print(f"回答：\n{answer}")


if __name__ == "__main__":
    main()
