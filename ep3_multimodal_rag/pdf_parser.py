"""
從 PDF 抽取文字與圖片。

依賴：
    pymupdf（import 時叫 fitz）
"""

import os

import fitz  # PyMuPDF


def extract_pdf(pdf_path: str, image_dir: str = "images") -> tuple[list[dict], list[dict]]:
    """
    抽取 PDF 的純文字與圖片。

    Returns:
        texts:       [{"page": int, "content": str}, ...]
        image_paths: [{"page": int, "path": str}, ...]
    """
    os.makedirs(image_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    texts, image_paths = [], []

    for page_num, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            texts.append({"page": page_num, "content": text})

        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            if pix.n > 4:  # CMYK → RGB
                pix = fitz.Pixmap(fitz.csRGB, pix)
            path = f"{image_dir}/p{page_num}_{img_index}.png"
            pix.save(path)
            image_paths.append({"page": page_num, "path": path})

    print(f"✓ 抽取完成：{len(texts)} 頁文字、{len(image_paths)} 張圖片")
    return texts, image_paths


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法：uv run python ep3_multimodal_rag/pdf_parser.py <pdf_path>")
        sys.exit(1)

    extract_pdf(sys.argv[1])
