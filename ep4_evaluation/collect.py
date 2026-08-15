"""
Ep-4 第一步：把各種 RAG 設定的「實際輸出」收集起來，存成 RAGAS 可以吃的資料集。

評估要有意義，前提是資料集必須是「真的跑出來的」，不是手寫的。
這支腳本把 Ep-3 的多模態 RAG 拆成六種設定跑同一批問題，
每題都記下它「真的撈到什麼」跟「真的答了什麼」。

六種設定（對應 Ep-3 踩過的坑）：
    text_k4          純文字 RAG（等同 Ep-1），top_k=4
    text_k9          純文字 RAG，top_k=9
    caption_k4       多模態，圖片轉述「不接」同頁文字，top_k=4   ← Ep-3 初版
    ctx_k4           多模態，圖片轉述「接上」同頁文字，top_k=4
    ctx_k9           多模態，接上下文 + top_k=9                  ← Ep-3 最終版
    ctx_k9_strict    同 ctx_k9，但換成 Ep-3 那句會讓模型過度保守的 prompt

使用方式：
    uv run python ep4_evaluation/collect.py --pdf measles-chapter.pdf
    uv run python ep4_evaluation/collect.py --pdf measles-chapter.pdf --configs ctx_k9
    uv run python ep4_evaluation/collect.py --pdf measles-chapter.pdf --rebuild

輸出：
    ep4_evaluation/collected/<config>.json   每個設定一份 RAGAS 資料集
    ep4_evaluation/collected/captions.json   圖片轉述快取（很慢，跑一次就好）

預備：
    ollama pull qwen2.5vl:7b llama3.1 nomic-embed-text
"""

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import fitz
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.insert(0, str(Path(__file__).parent))
from testset import TESTSET  # noqa: E402

VISION_MODEL = "qwen2.5vl:7b"
LLM_MODEL = "llama3.1"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80

OUT_DIR = Path(__file__).parent / "collected"
INDEX_ROOT = Path(__file__).parent / "indexes"
IMAGE_DIR = Path("./images")
CAPTION_CACHE = OUT_DIR / "captions.json"

# Ep-1 起就一直在用的版本：不指定拒答話術，只說「不確定就說不知道」
PROMPT_DEFAULT = (
    "你是一個文件問答助理，只能根據以下參考資料回答問題，"
    "不確定就直接說不知道，不要補充資料以外的內容。\n\n"
    "參考資料：\n{context}\n\n"
    "問題：{question}"
)

# Ep-3 一開始踩到的版本：明確要求模型覆誦一句拒答話術，
# 結果 llama3.1 即使答案就在 context 裡也會照抄這句收場。
PROMPT_STRICT = (
    "你是一個文件問答助理，只能根據以下參考資料回答問題。"
    "如果資料中找不到答案，請明確說「根據目前的文件，我找不到相關資訊」。\n\n"
    "參考資料：\n{context}\n\n"
    "問題：{question}"
)

CONFIGS = {
    "text_k4": {"index": "text", "top_k": 4, "prompt": PROMPT_DEFAULT,
                "label": "純文字 RAG，top_k=4"},
    "text_k9": {"index": "text", "top_k": 9, "prompt": PROMPT_DEFAULT,
                "label": "純文字 RAG，top_k=9"},
    "caption_k4": {"index": "caption", "top_k": 4, "prompt": PROMPT_DEFAULT,
                   "label": "多模態，轉述不接上下文，top_k=4（Ep-3 初版）"},
    "ctx_k4": {"index": "ctx", "top_k": 4, "prompt": PROMPT_DEFAULT,
               "label": "多模態，轉述接同頁文字，top_k=4"},
    "ctx_k9": {"index": "ctx", "top_k": 9, "prompt": PROMPT_DEFAULT,
               "label": "多模態，接上下文 + top_k=9（Ep-3 最終版）"},
    "ctx_k9_strict": {"index": "ctx", "top_k": 9, "prompt": PROMPT_STRICT,
                      "label": "同上，但用「請明確說找不到」的 prompt"},
}

CAPTION_PROMPT = (
    "你是一個文件分析助理。請詳細描述這張圖片的內容，"
    "如果是圖表，請說明它的類型、座標軸代表什麼、"
    "數據的數值與趨勢。描述會被用於後續的語意檢索，請盡量完整。"
)


# --------------------------------------------------------------------------
# 1. 拆 PDF、轉述圖片（結果會快取，因為視覺模型很慢）
# --------------------------------------------------------------------------

def extract_pdf(pdf_path: str) -> tuple[list[dict], list[dict]]:
    IMAGE_DIR.mkdir(exist_ok=True)
    doc = fitz.open(pdf_path)
    texts, image_paths = [], []

    for page_num, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            texts.append({"page": page_num, "content": text})

        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            if pix.n > 4:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            path = str(IMAGE_DIR / f"p{page_num}_{img_index}.png")
            pix.save(path)
            image_paths.append({"page": page_num, "path": path})

    return texts, image_paths


def load_caption_cache() -> dict:
    if CAPTION_CACHE.exists():
        return json.loads(CAPTION_CACHE.read_text())
    return {}


def caption_images(image_paths: list[dict]) -> dict:
    """對每張圖跑視覺模型轉述，結果寫進快取。"""
    cache = load_caption_cache()
    todo = [img for img in image_paths if img["path"] not in cache]

    if not todo:
        print(f"  圖片轉述：{len(image_paths)} 張全部命中快取")
        return cache

    vision = ChatOllama(model=VISION_MODEL, temperature=0)
    for i, img in enumerate(todo, 1):
        started = time.time()
        print(f"  [轉述 {i}/{len(todo)}] {img['path']} ...", end="", flush=True)
        with open(img["path"], "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        message = HumanMessage(content=[
            {"type": "text", "text": CAPTION_PROMPT},
            {"type": "image_url", "image_url": f"data:image/png;base64,{img_b64}"},
        ])
        cache[img["path"]] = vision.invoke([message]).content
        print(f" {time.time() - started:.0f}s")

    OUT_DIR.mkdir(exist_ok=True)
    CAPTION_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2))
    return cache


# --------------------------------------------------------------------------
# 2. 建三種索引變體
# --------------------------------------------------------------------------

def build_documents(variant: str, texts: list[dict],
                    image_paths: list[dict], captions: dict) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    docs: list[Document] = []

    for t in texts:
        for chunk in splitter.split_text(t["content"]):
            docs.append(Document(
                page_content=chunk,
                metadata={"type": "text", "page": t["page"]},
            ))

    if variant == "text":
        return docs  # 純文字：圖片整個丟掉，等同 Ep-1 的做法

    page_text_lookup = {t["page"]: t["content"] for t in texts}
    for img in image_paths:
        caption = captions[img["path"]]
        if variant == "ctx":
            # 把同頁文字接在轉述前面，幫圖片補回「它是什麼」的上下文
            nearby = page_text_lookup.get(img["page"], "").strip()
            page_content = f"{nearby}\n\n{caption}" if nearby else caption
        else:
            page_content = caption  # caption 變體：只有轉述，沒有上下文
        docs.append(Document(
            page_content=page_content,
            metadata={"type": "image", "page": img["page"],
                      "source_image": img["path"]},
        ))

    return docs


def get_index(variant: str, texts, image_paths, captions, rebuild: bool) -> Chroma:
    persist_dir = INDEX_ROOT / variant
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    if persist_dir.exists() and not rebuild:
        print(f"  索引 [{variant}]：沿用既有的 {persist_dir}")
        return Chroma(persist_directory=str(persist_dir),
                      embedding_function=embeddings)

    if persist_dir.exists():
        import shutil
        shutil.rmtree(persist_dir)

    docs = build_documents(variant, texts, image_paths, captions)
    print(f"  索引 [{variant}]：建立中（{len(docs)} 筆文件）...")
    persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma.from_documents(docs, embeddings,
                                 persist_directory=str(persist_dir))


# --------------------------------------------------------------------------
# 3. 跑問答、收集結果
# --------------------------------------------------------------------------

def format_docs(docs: list[Document]) -> str:
    parts = []
    for d in docs:
        tag = "（來自圖片描述）" if d.metadata.get("type") == "image" else ""
        parts.append(f"[第 {d.metadata.get('page', '?')} 頁]{tag}\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def run_config(name: str, cfg: dict, index: Chroma) -> list[dict]:
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    retriever = index.as_retriever(search_kwargs={"k": cfg["top_k"]})
    prompt = ChatPromptTemplate.from_template(cfg["prompt"])

    samples = []
    for i, item in enumerate(TESTSET, 1):
        started = time.time()
        print(f"  [{name} {i}/{len(TESTSET)}] {item['question'][:28]}... ",
              end="", flush=True)

        context_docs = retriever.invoke(item["question"])
        context = format_docs(context_docs)
        response = llm.invoke(
            prompt.format(context=context, question=item["question"])
        ).content

        samples.append({
            "user_input": item["question"],
            "retrieved_contexts": [d.page_content for d in context_docs],
            "response": response,
            "reference": item["reference"],
            # 下面是我們自己分析用的欄位，RAGAS 不會用到
            "_id": item["id"],
            "_source": item["source"],
            "_retrieved_types": [d.metadata.get("type") for d in context_docs],
        })
        print(f"{time.time() - started:.0f}s")

    return samples


def main():
    parser = argparse.ArgumentParser(description="收集各設定的 RAG 實際輸出（Ep-4）")
    parser.add_argument("--pdf", default="measles-chapter.pdf", help="來源 PDF")
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS),
                        help=f"要跑哪些設定，預設全跑。可選：{', '.join(CONFIGS)}")
    parser.add_argument("--rebuild", action="store_true", help="強制重建索引")
    args = parser.parse_args()

    unknown = [c for c in args.configs if c not in CONFIGS]
    if unknown:
        print(f"錯誤：不認識的設定 {unknown}")
        sys.exit(1)

    OUT_DIR.mkdir(exist_ok=True)

    print(f"[1/3] 拆解 PDF：{args.pdf}")
    texts, image_paths = extract_pdf(args.pdf)
    print(f"  ✓ {len(texts)} 頁文字、{len(image_paths)} 張圖片\n")

    print("[2/3] 圖片轉述（視覺模型，第一次會很慢）")
    captions = caption_images(image_paths)
    print()

    print(f"[3/3] 跑 {len(args.configs)} 組設定 × {len(TESTSET)} 題")
    needed = {CONFIGS[c]["index"] for c in args.configs}
    indexes = {
        v: get_index(v, texts, image_paths, captions, args.rebuild)
        for v in sorted(needed)
    }
    print()

    for name in args.configs:
        cfg = CONFIGS[name]
        print(f"── {name}：{cfg['label']}")
        samples = run_config(name, cfg, indexes[cfg["index"]])
        out_path = OUT_DIR / f"{name}.json"
        out_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2))
        print(f"  ✓ 已寫入 {out_path}\n")

    print("完成。接著跑：uv run python ep4_evaluation/evaluate.py --all")


if __name__ == "__main__":
    main()
