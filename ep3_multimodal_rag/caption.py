"""
用 Ollama 視覺模型把圖片轉成文字描述（用於 RAG 索引）。

依賴：
    ollama pull llama3.2-vision
"""

import base64

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

VISION_PROMPT = (
    "你是一個文件分析助理。請詳細描述這張圖片的內容。"
    "如果是圖表，請說明：圖表類型、X/Y 軸代表什麼、各數據點的數值與整體趨勢。"
    "如果是表格，請逐列摘要關鍵數字。"
    "如果是流程圖，請說明每個步驟的意義。"
    "描述會被用於語意檢索，請盡量完整，避免遺漏數字細節。"
)


def caption_image(image_path: str, vision: ChatOllama) -> str:
    """
    讀取圖片並用視覺模型生成描述。

    Args:
        image_path: PNG / JPEG 路徑
        vision:     ChatOllama(model="llama3.2-vision")

    Returns:
        描述文字（越詳細越好，供 RAG 嵌入用）
    """
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")

    message = HumanMessage(content=[
        {"type": "text", "text": VISION_PROMPT},
        {"type": "image_url", "image_url": f"data:image/png;base64,{img_b64}"},
    ])
    return vision.invoke([message]).content


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法：uv run python ep3_multimodal_rag/caption.py <image_path>")
        sys.exit(1)

    vision = ChatOllama(model="llama3.2-vision", temperature=0)
    result = caption_image(sys.argv[1], vision)
    print(result)
