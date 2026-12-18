"""建库：论文 PDF → 按页切块 → 本地嵌入 → 存入 chromadb + 构建 BM25 索引。

增量索引：每个 chunk 的元数据记录所属文档与内容 MD5 hash，
重建时 hash 未变的文档直接复用（不重新切块/嵌入），
hash 变化的只删除旧块重建新块；未传参时自动扫描 papers/*.pdf，
库中对应文件已删除的文档自动移除。

页数是引用的命根子：PDF 的每个块都带真实页码存进元数据（Day 3 做 [第X页] 引用时用），
txt/md 顺手支持（page 为 None，表示没有页码概念）。
"""
import glob
import hashlib
import os
import sys

import chromadb

import pdf_loader
import rag_lib


def doc_hash(text):
    """文档内容 MD5：内容一个字没变 hash 就不变，用来判断是否需要重建。"""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def load_doc_chunks(doc_path):
    """按扩展名分派解析器，统一返回块列表 [{"text": 文本, "page": 页码或 None}, ...]。"""
    ext = os.path.splitext(doc_path)[1].lower()
    if ext == ".pdf":
        return pdf_loader.load_pdf_chunks(doc_path)
    with open(doc_path, encoding="utf-8") as f:
        text = f.read()
    return [{"text": t, "page": None} for t in rag_lib.split_text(text)]


def main():
    # Windows 控制台默认 GBK，✓ 等字符可能打印失败；统一按 UTF-8 输出
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) < 2:
        # 未传参时自动扫描 papers/ 下全部论文，避免手动列清单遗漏
        doc_paths = (
            sorted(glob.glob("papers/*.pdf"))
            + sorted(glob.glob("papers/*.txt"))
            + sorted(glob.glob("papers/*.md"))
        )
        if not doc_paths:
            print("papers/ 目录下没有 .pdf/.txt/.md 文件，也未指定文档路径，中止。")
            return
        print(f"未指定文档，自动扫描 papers/ 目录：共 {len(doc_paths)} 份")
    else:
        doc_paths = sys.argv[1:]

    db = chromadb.PersistentClient(path="./chroma_db")
    collection = db.get_or_create_collection(
        name="docs",
        metadata={"hnsw:space": "cosine"},
    )

    # 读取库里现状：chunk_id -> (doc_hash, doc_name)
    existing = collection.get(include=["metadatas"])
    db_meta = {}
    for cid, meta in zip(existing["ids"], existing["metadatas"]):
        meta = meta or {}
        db_meta[cid] = (meta.get("doc_hash"), meta.get("doc_name"))

    # 载入 BM25 索引（不存在则从空索引开始）
    bm25 = rag_lib.Bm25.load("bm25_index.json")

    # 解析本次输入的文档：文件名 -> 块列表
    input_docs = {}
    for doc_path in doc_paths:
        name = os.path.basename(doc_path)
        input_docs[name] = load_doc_chunks(doc_path)

    # ① 删除：库里存在但本次没传入的文档（支持"文档删除"同步）
    in_db = {meta[1] for meta in db_meta.values() if meta[1]}
    for name in sorted(in_db - set(input_docs)):
        stale = [cid for cid, (h, dn) in db_meta.items() if dn == name]
        collection.delete(ids=stale)
        bm25.remove_chunks(stale)
        print(f"[{name}] 本次未传入，已删除库中 {len(stale)} 段")

    # ② 更新/新增：hash 未变 → 跳过；hash 变化 → 删旧建新
    added = 0
    reused = 0
    for name, chunks in input_docs.items():
        # 用全部块的文本拼起来算 hash：论文内容一个字没变就不重建
        new_hash = doc_hash("\n".join(c["text"] for c in chunks))
        old = [cid for cid, (h, dn) in db_meta.items() if dn == name]
        if old and all(db_meta[c][0] == new_hash for c in old):
            print(f"[{name}] 内容未变化，跳过（复用 {len(old)} 段）")
            reused += len(old)
            continue
        if old:
            collection.delete(ids=old)
            bm25.remove_chunks(old)
            print(f"[{name}] 内容已变化，删除旧 {len(old)} 段后重建")

        texts = [c["text"] for c in chunks]
        pages = [c["page"] for c in chunks]
        ids = [f"{name}-{i}" for i in range(len(texts))]
        vectors = rag_lib.embed_texts_local(texts)  # 默认 is_query=False → passage: 前缀
        # 元数据带页码；txt/md 没有页码概念，不写 page 字段（避免落库 None 报错）
        metadatas = []
        for p in pages:
            meta = {"doc_name": name, "doc_hash": new_hash}
            if p is not None:
                meta["page"] = p
            metadatas.append(meta)
        # 用 upsert 而不是 add：chromadb 1.5.x 中 add 遇到已存在的 id 时
        # 不会更新元数据（实测 metadatas 落库为 None），upsert 则正常写入
        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=texts,
            metadatas=metadatas,
        )
        bm25.add_chunks(ids, texts, name)
        added += len(texts)
        print(f"[{name}] 切 {len(texts)} 段并嵌入完成")

    # ③ 保存 BM25 索引
    bm25.refresh_stats()
    bm25.save("bm25_index.json")

    print(f"完成 ✓ 新增/更新 {added} 段，复用 {reused} 段，库中共 {collection.count()} 段")
    print('提示：提问用  python ask_db.py "你的问题"；评测用  python eval_retrieval.py')


if __name__ == "__main__":
    main()
