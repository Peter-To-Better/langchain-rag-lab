"""
把 PDF 的文字與圖片描述，一起嵌入存進 Chroma 向量庫。

依賴：
    ollama pull qwen2.5vl:7b
    ollama pull nomic-embed-text
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from caption import caption_image
from pdf_parser import extract_pdf

CHROMA_DIR = "./chroma_db"
IMAGE_DIR = "./images"

VISION_MODEL = "qwen2.5vl:7b"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80


def build_index(pdf_path: str) -> Chroma:
    """
    從 PDF 建立向量索引，同時收錄文字與圖片描述。
    建好的 Chroma 會持久化到 CHROMA_DIR。
    """
    vision = ChatOllama(model=VISION_MODEL, temperature=0)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    texts, image_paths = extract_pdf(pdf_path, image_dir=IMAGE_DIR)
    docs: list[Document] = []

    # 文字 chunks
    for t in texts:
        for chunk in splitter.split_text(t["content"]):
            docs.append(Document(
                page_content=chunk,
                metadata={"type": "text", "page": t["page"]},
            ))

    # 圖片 → 視覺模型轉述 → 也當成 Document
    # 圖片轉述只看得到「畫面裡有什麼」，看不到這張圖是誰、屬於哪個主題——
    # 那個資訊通常只存在於同一頁的周邊文字（例如圖說「圖四 XX病 發生率地理分布圖」）。
    # 把該頁文字接在轉述前面一起嵌入，等於幫圖片補回「它是什麼」的上下文。
    page_text_lookup = {t["page"]: t["content"] for t in texts}
    total_imgs = len(image_paths)
    for i, img in enumerate(image_paths):
        print(f"  [圖片 {i + 1}/{total_imgs}] 轉述中：{img['path']}")
        caption = caption_image(img["path"], vision)
        nearby_text = page_text_lookup.get(img["page"], "").strip()
        page_content = f"{nearby_text}\n\n{caption}" if nearby_text else caption
        docs.append(Document(
            page_content=page_content,
            metadata={
                "type": "image",
                "page": img["page"],
                "source_image": img["path"],
            },
        ))

    print(f"\n建立索引中（共 {len(docs)} 筆文件）...")
    vectorstore = Chroma.from_documents(
        docs,
        embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"✓ 索引建立完成，已儲存至 {CHROMA_DIR}")
    return vectorstore


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法：uv run python ep3_multimodal_rag/build_index.py <pdf_path>")
        sys.exit(1)

    build_index(sys.argv[1])
