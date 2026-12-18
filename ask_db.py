"""ask_db.py —— 论文问答命令行入口：混合检索 + LLM 精排 + 生成回答。

用法：python ask_db.py "你的问题"
回答之后列出引用来源：哪篇论文、第几页、段落开头。
"""
import sys

import chromadb

import rag_lib


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        print('用法：python ask_db.py "你的问题"')
        return
    question = sys.argv[1]

    db = chromadb.PersistentClient(path="./chroma_db")
    collection = db.get_collection(name="docs")
    print(f"已连接向量数据库，共 {collection.count()} 段")

    try:
        client = rag_lib.get_client()
    except RuntimeError as e:
        print(e)
        return

    # ① 混合检索：向量 + BM25 双路召回，RRF 融合取 top-6
    bm_names = rag_lib.Bm25.load("bm25_index.json")
    if rag_lib.is_vague_paper_question(question, {e["doc"] for e in bm_names.docs.values()}):
        print("\n—— AI 回答 ——")
        print(rag_lib.VAGUE_CLARIFY_REPLY)
        return
    hits = rag_lib.hybrid_retrieve(collection, question)
    if not hits:
        print("\n没有检索到相关内容。")
        return

    # ② LLM 精排：按「能否回答问题」重新排序，取 top-3（多篇对比时保证每篇都有代表段）
    top = rag_lib.rerank_with_coverage(client, question, hits, top_k=3)

    # ③ 生成回答：把精排结果映射回带论文名/页码的完整信息，提示词据此标 [第X页]
    by_text = {h["text"]: h for h in hits}
    contexts = [
        {"text": t, "doc": by_text[t]["doc"], "page": by_text[t].get("page")}
        for t, _ in top
    ]
    print("\n—— AI 回答 ——")
    answer = rag_lib.ask_llm(client, question, contexts)
    print(answer)

    # ④ 打印引用来源：哪篇论文 + 第几页（按精排后的顺序）
    print("\n—— 引用来源 ——")
    for i, (text, _) in enumerate(top, 1):
        h = by_text.get(text)
        if h is None:
            continue
        page = f"第{h['page']}页" if h.get("page") is not None else "无页码"
        print(f"[{i}] {h['doc']} · {page} · {text[:60]}…")


if __name__ == "__main__":
    main()
