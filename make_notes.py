"""make_notes.py —— 四段式结构化笔记：动机/方法/结果/局限，每节带页码引用，导出 markdown。

流程：逐页提炼要点（v4-flash,map）→ 全篇要点合成四节笔记（v4-pro,reduce）。
用法：
    python make_notes.py              # 全部论文
    python make_notes.py pone         # 只生成文件名含 pone 的论文
输出：notes/<论文名>.md
"""
import concurrent.futures
import os
import sys

import pdf_loader
import rag_lib

PAGE_SLICE = 1500  # 每页文字按此长度切片后逐个提炼，防超长页丢内容

MAP_PROMPT = """下面是一篇论文某一页的片段。请提炼与论文研究相关的要点：每条不超过 40 字，只保留对理解论文有帮助的信息；忽略页眉页脚、DOI、参考文献格式、图表编号等杂物；没有实质内容的输出「无要点」。
输出格式：一行一条，以「- 」开头。
片段：
{text}"""

REDUCE_PROMPT = """下面是一篇论文《{name}》逐页提炼的要点（每行开头的「第X页」是该行要点的来源页码）。请据此撰写一篇结构化阅读笔记，严格分四节：

## 动机
## 方法
## 结果
## 局限

要求：
1. 只根据下面的要点撰写，不要编造要点之外的内容；某节确实没有依据就写「论文中未明确提及」；
2. 每个事实性陈述末尾标注来源页码，如 [第3页]；同一陈述来自多页就标多个；
3. 「局限」优先写论文自己承认的局限与未来工作，从要点里归纳时保持客观；
4. 直接输出四节 markdown，不要输出其他任何文字。

要点：
{digest}"""


def page_slices(text):
    return [text[i:i + PAGE_SLICE] for i in range(0, len(text), PAGE_SLICE)]


def map_page(client, text):
    resp = client.chat.completions.create(
        model=rag_lib.RERANK_MODEL,
        messages=[
            {"role": "system", "content": "你是论文摘要助手，按要求提炼要点。"},
            {"role": "user", "content": MAP_PROMPT.format(text=text)},
        ],
        temperature=0,
    )
    return (resp.choices[0].message.content or "").strip()


def clean_points(raw):
    """把 map 输出清洗成要点列表：去编号符、去「无要点」、跨切片去重保序。"""
    points = []
    for ln in raw.splitlines():
        p = ln.strip().lstrip("-•·* ").strip()
        if p and "无要点" not in p:
            points.append(p)
    return list(dict.fromkeys(points))


def reduce_note(client, name, digest_lines):
    resp = client.chat.completions.create(
        model=rag_lib.LLM_MODEL,
        messages=[
            {"role": "system", "content": "你是论文阅读笔记助手，严格按要求输出。"},
            {"role": "user", "content": REDUCE_PROMPT.format(name=name, digest="\n".join(digest_lines))},
        ],
        temperature=0.3,
    )
    return (resp.choices[0].message.content or "").strip()


def map_pages(client, page_texts, workers=6, progress=None):
    """并行逐页提炼：页与页互相独立，串行 60~90 秒压到 15~30 秒。

    page_texts 为 {页码: 页文本}；progress(page_no, points) 每完成一页回调一次
    （完成顺序不定，前端按完成数展示进度）。单页失败不拖垮整体，记一条错误要点。
    """
    results = {}

    def work(p, text):
        try:
            points = []
            for s in page_slices(text):
                points.extend(clean_points(map_page(client, s)))
            return p, points
        except Exception as e:
            return p, [f"[提炼失败] {e}"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(work, p, text) for p, text in page_texts.items()]
        for fut in concurrent.futures.as_completed(futures):
            p, points = fut.result()
            results[p] = points
            if progress:
                progress(p, points)
    return results


def make_note(client, pdf_path):
    name = os.path.basename(pdf_path)
    chunks = pdf_loader.load_pdf_chunks(pdf_path)
    pages = {}
    for c in chunks:
        pages.setdefault(c["page"], []).append(c["text"])
    total = len(pages)
    print(f"[{name}] 共 {total} 页，并行逐页提炼要点（6 线程）…")
    done = 0

    def on_page(p, points):
        nonlocal done
        done += 1
        print(f"  已完成 {done}/{total} 页（第{p}页）")

    page_points = map_pages(client, {p: "\n".join(pages[p]) for p in pages}, progress=on_page)
    digest_lines = [
        f"第{p}页：{'；'.join(page_points[p])}" if page_points[p] else f"第{p}页：无要点"
        for p in sorted(page_points)
    ]
    print(f"[{name}] 合成四节笔记…")
    return reduce_note(client, name, digest_lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        client = rag_lib.get_client()
    except RuntimeError as e:
        print(e)
        return
    keyword = sys.argv[1] if len(sys.argv) > 1 else ""
    pdfs = sorted(f for f in os.listdir("papers") if f.lower().endswith(".pdf") and keyword in f)
    if not pdfs:
        print("papers/ 下没有匹配的 PDF")
        return
    os.makedirs("notes", exist_ok=True)
    for f in pdfs:
        body = make_note(client, os.path.join("papers", f))
        stem = os.path.splitext(f)[0]
        out = os.path.join("notes", stem + ".md")
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(
                f"# 《{stem}》结构化阅读笔记\n\n"
                f"> 由 paper-qa 自动生成，内容请以原文为准；文中 [第X页] 为 PDF 页码。\n\n"
                f"{body}\n"
            )
        print(f"已导出 {out}\n")


if __name__ == "__main__":
    main()
