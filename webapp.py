"""paper-qa 网页版：FastAPI + SSE。

上传 PDF → 渐进索引（切块 0.1 秒 + BM25 立即可问 → 后台补向量，完成后自动升级混合检索）
问答（论文限定 + 跨语言双语查询 + 句末 [第X页]）
笔记（逐页要点实时滚动 → 四节并行流式生成，导出 markdown）
"""
import json
import os
import queue
import threading
import time

import chromadb
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

import make_notes
import pdf_loader
import rag_lib

app = FastAPI(title="paper-qa 论文阅读问答")

PENDING = {}  # doc_name -> {"chunks": [{"text","page"}, ...]}  嵌入未完成的论文

SECTION_ORDER = ["动机", "方法", "结果", "局限"]
SECTION_PROMPT = """下面是论文《{name}》逐页提炼的要点（每行开头的「第X页」是来源页码）。请只撰写「{section}」这一节（150 字以内），规则：
1. 只根据要点撰写，不要编造要点之外的内容；确实没有依据就写「论文中未明确提及」；
2. 每个事实性陈述末尾标注来源页码，如 [第3页]；
3. 直接输出该节正文，不要输出节标题，不要用列表符号。
要点：
{digest}"""


def sse(obj):
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def get_collection():
    db = chromadb.PersistentClient(path="./chroma_db")
    return db.get_or_create_collection(name="docs", metadata={"hnsw:space": "cosine"})


def embed_in_background(name, chunks):
    """后台嵌入：完成后 upsert 进 chroma，PENDING 移除，检索自动升级为混合。"""
    try:
        col = get_collection()
        col.delete(where={"doc_name": name})  # 重传同名的旧块先清
        texts = [c["text"] for c in chunks]
        vecs = rag_lib.embed_texts_local(texts)
        col.upsert(
            ids=[f"{name}-{i}" for i in range(len(texts))],
            embeddings=vecs,
            documents=texts,
            metadatas=[{"doc_name": name, "page": c["page"]} for c in chunks],
        )
    except Exception as e:
        print(f"[嵌入失败] {name}: {e}")
    finally:
        PENDING.pop(name, None)


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/papers")
def papers():
    names = sorted(f for f in os.listdir("papers") if f.lower().endswith(".pdf"))
    return {"papers": names}


@app.get("/status")
def status():
    """渐进索引进度：pending 为向量索引尚未建完的论文名。前端轮询它展示「就绪」信号。"""
    return {"pending": list(PENDING)}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    fname = os.path.basename(file.filename or "paper.pdf")
    if not fname.lower().endswith(".pdf"):
        return {"error": "仅支持 PDF 文件"}
    path = os.path.join("papers", fname)
    with open(path, "wb") as f:
        f.write(await file.read())
    chunks = pdf_loader.load_pdf_chunks(path)
    if not chunks:
        return {"error": "PDF 没有可提取的文字（扫描版暂不支持 OCR）"}
    # ① 渐进索引第一步：BM25 入库，立即可问
    texts = [c["text"] for c in chunks]
    ids = [f"{fname}-{i}" for i in range(len(texts))]
    bm = rag_lib.Bm25.load("bm25_index.json")
    bm.remove_chunks([cid for cid, e in bm.docs.items() if e["doc"] == fname])
    bm.add_chunks(ids, texts, fname)
    bm.refresh_stats()
    bm.save("bm25_index.json")
    # ② 后台补向量
    PENDING[fname] = {"chunks": chunks}
    threading.Thread(target=embed_in_background, args=(fname, chunks), daemon=True).start()
    return {
        "ok": True, "name": fname, "chunks": len(chunks),
        "pages": max(c["page"] for c in chunks),
    }


@app.post("/delete")
def delete(payload: dict):
    """移除一篇论文：清索引（chroma + BM25），PDF 移入 papers_deleted/（可恢复）。"""
    name = payload.get("name") or ""
    path = os.path.join("papers", name)
    if not name or not os.path.exists(path):
        return {"error": "论文不存在"}
    col = get_collection()
    col.delete(where={"doc_name": name})
    bm = rag_lib.Bm25.load("bm25_index.json")
    stale = [cid for cid, e in bm.docs.items() if e["doc"] == name]
    bm.remove_chunks(stale)
    bm.refresh_stats()
    bm.save("bm25_index.json")
    os.makedirs("papers_deleted", exist_ok=True)
    os.replace(path, os.path.join("papers_deleted", name))
    return {"ok": True, "removed": name, "chunks": len(stale)}


@app.post("/ask")
def ask(payload: dict):
    question = (payload.get("question") or "").strip()
    scope = payload.get("scope") or None  # 论文名或论文名列表（多选对比）；None = 全部论文
    if isinstance(scope, str):
        scope = [scope]
    if not question:
        return {"error": "问题不能为空"}

    def event_stream():
        try:
            t0 = time.time()
            if rag_lib.is_greeting(question):
                yield sse({"type": "thinking", "text": "识别为问候，无需检索，直接回复"})
                for ch in rag_lib.GREETING_REPLY:
                    yield sse({"type": "token", "text": ch})
                    time.sleep(0.02)
                yield sse({"type": "done", "elapsed": round(time.time() - t0, 1)})
                return

            # 模糊指代守卫：「这篇论文」但没点名也没选范围 → 澄清而不是瞎猜一篇
            if not scope:
                bm_names = rag_lib.Bm25.load("bm25_index.json")
                doc_names = {e["doc"] for e in bm_names.docs.values()}
                if rag_lib.is_vague_paper_question(question, doc_names):
                    yield sse({"type": "thinking", "text": "检测到模糊指代，需要澄清"})
                    for ch in rag_lib.VAGUE_CLARIFY_REPLY:
                        yield sse({"type": "token", "text": ch})
                        time.sleep(0.02)
                    yield sse({"type": "done", "elapsed": round(time.time() - t0, 1)})
                    return

            yield sse({"type": "thinking", "text": "正在混合检索（向量 + BM25 双路召回）…"})
            collection = get_collection()
            candidates = rag_lib.hybrid_retrieve(collection, question, top_n=6, doc_scope=scope)

            # 渐进索引兜底：上传后嵌入未完成时，向量路看不到该论文，用 BM25 补上
            if PENDING:
                bm = rag_lib.Bm25.load("bm25_index.json")
                for cid, s in bm.score_top(question, 8):
                    doc = bm.docs[cid]["doc"]
                    if doc not in PENDING:
                        continue
                    if scope and doc != scope:
                        continue
                    if any(c["id"] == cid for c in candidates):
                        continue
                    idx = int(cid.rsplit("-", 1)[1])
                    ch = PENDING[doc]["chunks"][idx]
                    candidates.append({
                        "id": cid, "text": ch["text"], "score": round(s, 2),
                        "doc": doc, "page": ch["page"],
                    })
            if not candidates:
                yield sse({"type": "error", "text": "没有检索到相关内容，请先上传论文或换个问法。"})
                return
            yield sse({"type": "thinking",
                       "text": f"✓ 检索到 {len(candidates)} 段候选（{time.time() - t0:.1f} 秒）"})

            yield sse({"type": "thinking", "text": "正在用 LLM 重排序…"})
            client = rag_lib.get_client()
            hits = rag_lib.rerank_with_coverage(client, question, candidates, top_k=3)
            yield sse({"type": "thinking", "text": f"✓ 重排序完成，选出最相关的 {len(hits)} 段"})
            by_text = {c["text"]: c for c in candidates}
            yield sse({"type": "chunks", "chunks": [
                {"text": text, "doc": by_text[text]["doc"], "page": by_text[text].get("page")}
                for text, _ in hits
            ]})

            yield sse({"type": "thinking", "text": "正在生成回答…"})
            contexts = [
                {"text": t, "doc": by_text[t]["doc"], "page": by_text[t].get("page")}
                for t, _ in hits
            ]
            for delta in rag_lib.ask_llm_stream(client, question, contexts):
                yield sse({"type": "token", "text": delta})
            yield sse({"type": "done", "elapsed": round(time.time() - t0, 1)})
        except Exception as e:
            yield sse({"type": "error", "text": str(e)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/note")
def note(payload: dict):
    name = payload.get("name") or ""
    path = os.path.join("papers", name)
    if not os.path.exists(path):
        return {"error": "论文不存在"}

    def event_stream():
        try:
            client = rag_lib.get_client()
            chunks = pdf_loader.load_pdf_chunks(path)
            pages = {}
            for c in chunks:
                pages.setdefault(c["page"], []).append(c["text"])
            page_nos = sorted(pages)
            yield sse({"type": "note_start", "pages": len(page_nos), "name": name})

            # ① map：6 线程并行逐页提炼，每完成一页立即推给前端（首可见内容 2~4 秒）
            progress_q = queue.Queue()
            page_points = {}
            map_done = threading.Event()

            def run_map():
                nonlocal page_points
                try:
                    page_points = make_notes.map_pages(
                        client, {p: "\n".join(pages[p]) for p in pages},
                        progress=lambda p, pts: progress_q.put((p, pts)),
                    )
                finally:
                    map_done.set()

            threading.Thread(target=run_map, daemon=True).start()
            done = 0
            while done < len(page_nos):
                try:
                    p, points = progress_q.get(timeout=300)
                except queue.Empty:
                    yield sse({"type": "error", "text": "要点提炼超时，请重试"})
                    return
                done += 1
                yield sse({"type": "note_progress", "page": p, "total": len(page_nos),
                           "done": done, "points": points})
            map_done.wait()

            digest_lines = [
                f"第{p}页：{'；'.join(page_points[p])}" if page_points[p] else f"第{p}页：无要点"
                for p in page_nos
            ]
            digest_text = "\n".join(digest_lines)

            # ② reduce：四节并行流式，节标题先出骨架，内容打字机
            q_out = queue.Queue()

            def gen_section(sec):
                try:
                    resp = client.chat.completions.create(
                        model=rag_lib.LLM_MODEL,
                        messages=[
                            {"role": "system", "content": "你是论文阅读笔记助手，严格按要求输出。"},
                            {"role": "user", "content": SECTION_PROMPT.format(
                                name=name, section=sec, digest=digest_text)},
                        ],
                        temperature=0.3,
                        stream=True,
                    )
                    q_out.put(("header", sec))
                    for ch in resp:
                        d = ch.choices[0].delta.content
                        if d:
                            q_out.put(("token", sec, d))
                except Exception as e:
                    q_out.put(("error", sec, str(e)))
                finally:
                    q_out.put(("sec_done", sec))

            for sec in SECTION_ORDER:
                threading.Thread(target=gen_section, args=(sec,), daemon=True).start()

            finished = 0
            while finished < len(SECTION_ORDER):
                try:
                    item = q_out.get(timeout=180)
                except queue.Empty:
                    yield sse({"type": "error", "text": "生成超时，请重试"})
                    return
                if item[0] == "header":
                    yield sse({"type": "note_header", "section": item[1]})
                elif item[0] == "token":
                    yield sse({"type": "note_token", "section": item[1], "text": item[2]})
                elif item[0] == "error":
                    yield sse({"type": "note_token", "section": item[1], "text": f"（本节生成失败：{item[2]}）"})
                    finished += 1
                else:
                    finished += 1
            yield sse({"type": "note_done", "name": name})
        except Exception as e:
            yield sse({"type": "error", "text": str(e)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    def _warmup():
        """启动即预热:后台加载嵌入模型并做一次空嵌入,首次提问不再等 40 秒冷启动。"""
        try:
            rag_lib.embed_texts_local(["预热"])
            print("✓ 嵌入模型已预热,检索就绪")
        except Exception as e:
            print(f"预热失败(不影响使用,首次提问会慢): {e}")

    threading.Thread(target=_warmup, daemon=True).start()
    print("paper-qa 网页版已启动：本机访问  http://127.0.0.1:8000")
    print("同一 WiFi 的同学访问：http://<你电脑的局域网IP>:8000（ipconfig 可查）")
    uvicorn.run(app, host="0.0.0.0", port=8000)
