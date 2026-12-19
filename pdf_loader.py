"""pdf_loader.py — PDF 按页切块，每块带页码，供后面入库检索用。

用法（在 paper-qa 目录下）：
    .venv/Scripts/python.exe pdf_loader.py
扫描 papers/ 下所有 .pdf,打印每篇的页数、块数和首块预览。
"""
import os
import sys

import pymupdf

from rag_lib import split_text


def load_pdf_chunks(pdf_path, chunk_size=500, overlap=50):
    """把一篇 PDF 切成带页码的文本块。

    规则：
    - 逐页取文字，空页跳过；
    - 页内文字超过 chunk_size 才切块，切法复用 rag_lib.split_text；
    - 块永远不跨页——页码是引用的命根子，跨页就没法标"第几页"。

    返回：[{"text": 文本, "page": 页码(从 1 起)}, ...]
    """
    doc = pymupdf.open(pdf_path)
    chunks = []
    for i in range(doc.page_count):
        text = doc.load_page(i).get_text().strip()
        if not text:
            continue
        if len(text) > chunk_size:
            blocks = split_text(text, chunk_size, overlap)
        else:
            blocks = [text]
        for b in blocks:
            chunks.append({"text": b, "page": i + 1})
    doc.close()
    return chunks


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # 防 Windows 控制台 GBK 乱码
    pdf_dir = "papers"
    pdf_files = sorted(f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf"))
    if not pdf_files:
        print(f"{pdf_dir}/ 下没有 PDF,请先放入测试论文")
        return
    for fname in pdf_files:
        path = os.path.join(pdf_dir, fname)
        # 先开一次只为拿总页数，切块交给 load_pdf_chunks
        doc = pymupdf.open(path)
        pages = doc.page_count
        doc.close()
        chunks = load_pdf_chunks(path)
        preview = chunks[0]["text"][:80] if chunks else "(这篇没有文字)"
        print(f"{fname} | {pages} 页 | {len(chunks)} 块 | 首块预览: {preview}")


if __name__ == "__main__":
    main()
