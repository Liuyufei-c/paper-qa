"""离线评测（paper-qa 版）：检索质量（页级 Hit@k / MRR）+ 答案正确率（LLM 判分）
+ 引用准确率（[第X页] 是否命中正确页码）+ 时延统计。

评测流程（对评测集里每个问题）：
1. 混合检索 top-6（论文限定 + 双语查询自动生效，走真实用户链路）；
2. 页级 Hit@k / MRR：预期答案所在论文且页码正确的段是否进入前 k；
3. 完整链路（粗筛 → LLM 精排 top-3 → 生成），统计各环节时延；
4. LLM 判分：裁判模型对比生成回答与参考答案，输出 1/0；
5. 引用准确率：从生成回答中提取 [第X页]，与评测集标注的正确页码比对。

结果输出到 docs/评测报告.md。双模型对比：换 rag_lib.LOCAL_EMBED_MODEL、
重建库后重跑本脚本即可，报告按模型名分别落盘。
"""
import json
import re
import sys
import time
from datetime import date

import chromadb

import rag_lib

TEST_SET = "data/评测集.json"
TOP_N = 6


def extract_cited_pages(answer):
    """从回答里提取引用的页码：[第X页] 与 [《论文名》第X页] 两种格式。"""
    found = set()
    for pat in (r"\[第(\d+)页\]", r"\[《[^》]+》第(\d+)页\]"):
        for m in re.findall(pat, answer):
            found.add(int(m))
    return found


def judge_answer(client, question, reference, answer):
    """LLM 判分：裁判模型判断生成回答是否正确回答了问题，返回 (1/0, 一句话理由)。

    理由落盘存档，方便审计裁判噪声——评测数字要写进 README，必须可复查。
    """
    prompt = (
        "你是评测裁判。请判断「生成回答」是否正确回答了用户问题。\n"
        "以「参考答案」的要点为准：要点齐全且语义一致算正确（措辞不同没关系）；\n"
        "参考答案要求拒答时（资料未提及），生成回答明确表示资料里没有也算正确。\n"
        "先输出数字 1（正确）或 0（错误），再输出冒号和一句话理由。\n\n"
        f"问题：{question}\n"
        f"参考答案：{reference}\n"
        f"生成回答：{answer}"
    )
    resp = client.chat.completions.create(
        model=rag_lib.JUDGE_MODEL,
        messages=[
            {"role": "system", "content": "你是严格的评测裁判，按格式输出。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )
    text = resp.choices[0].message.content or ""
    digits = re.findall(r"[01]", text.split("：")[0].split(":")[0][:40])
    ok = digits[-1] == "1" if digits else False
    reason = text.split("：", 1)[-1].split(":", 1)[-1].strip() if ("：" in text or ":" in text) else text
    return ok, reason


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    db = chromadb.PersistentClient(path="./chroma_db")
    collection = db.get_collection(name="docs")
    client = rag_lib.get_client()

    with open(TEST_SET, encoding="utf-8") as f:
        test_set = json.load(f)
    refuse_n = sum(1 for item in test_set if not item.get("docs"))

    # 统计容器
    hit = {"hit1": 0, "hit3": 0, "hit6": 0, "mrr": 0.0, "n": 0}
    lat = {"retrieve": [], "rerank": [], "generate": [], "judge": []}
    correct = 0
    judged = 0
    keep_after_rerank = 0
    keep_n = 0
    cite_hit = 0
    cite_den = 0
    cite_any = 0
    cite_den_all = 0
    rows = []
    details = []  # 每题完整答案 + 裁判理由，落盘存档供审计

    print(f"评测集共 {len(test_set)} 题（{refuse_n} 道拒答题），嵌入模型：{rag_lib.LOCAL_EMBED_MODEL}")
    print("开始评测（含 LLM 判分与引用核对，约需十几分钟）…\n")

    for i, item in enumerate(test_set, 1):
        q = item["question"]
        expect = item.get("docs") or []
        pages = item.get("pages") or []

        # ① 混合检索（真实链路：论文名自动限定 + 跨语言双语查询）
        t0 = time.time()
        candidates = rag_lib.hybrid_retrieve(collection, q, top_n=TOP_N)
        t1 = time.time()
        lat["retrieve"].append(t1 - t0)

        # ② 页级 Hit / MRR：预期论文 + 正确页码的段进入前 k 即命中
        rank = None
        if expect:
            for pos, c in enumerate(candidates, 1):
                if c["doc"] in expect and (not pages or c.get("page") in pages):
                    rank = pos
                    break
            hit["n"] += 1
            if rank is not None:
                if rank <= 1:
                    hit["hit1"] += 1
                if rank <= 3:
                    hit["hit3"] += 1
                hit["hit6"] += 1
                hit["mrr"] += 1 / rank

        # ③ 精排 → 生成
        t2 = time.time()
        top = rag_lib.rerank_llm(
            client, q, [(c["text"], c["score"]) for c in candidates], top_k=3
        )
        t3 = time.time()
        text2cand = {c["text"]: c for c in candidates}
        contexts = [
            {"text": t, "doc": text2cand[t]["doc"], "page": text2cand[t].get("page")}
            for t, _ in top
        ]
        answer = rag_lib.ask_llm(client, q, contexts)
        t4 = time.time()
        lat["rerank"].append(t3 - t2)
        lat["generate"].append(t4 - t3)

        # ④ 精排保留：正确答案（论文+页码）是否仍在精排后的 top-3 里
        if expect and pages:
            keep_n += 1
            if any(
                text2cand[t]["doc"] in expect and text2cand[t].get("page") in pages
                for t, _ in top
            ):
                keep_after_rerank += 1

        # ⑤ LLM 判分
        t5 = time.time()
        ok, reason = judge_answer(client, q, item["answer"], answer)
        lat["judge"].append(time.time() - t5)
        judged += 1
        correct += ok

        # ⑥ 引用准确率：提取回答里的 [第X页]，与正确页码比对
        cited = extract_cited_pages(answer)
        details.append({
            "no": i, "question": q, "answer": answer, "citations": sorted(cited),
            "rank": rank, "judged": bool(ok), "reason": reason,
        })
        if pages:
            cite_den_all += 1
            if cited:
                cite_any += 1
            if ok:  # 分母 = 判分正确且题目有页码的题（引用错得再对，答错也没意义）
                cite_den += 1
                if cited & set(pages):
                    cite_hit += 1

        fmt = lambda r: f"{r}" if r else "✗"
        rows.append(
            f"| {i} | {q[:34]} | {fmt(rank)} | {'✓' if ok else '✗'} | "
            f"{sorted(cited) if cited else '无引用'} |"
        )
        print(f"[{i}/{len(test_set)}] {q[:30]}… rank={rank} 判分={'✓' if ok else '✗'} 引用={sorted(cited) if cited else '无'}")

    # 汇总
    n = hit["n"]
    h1, h3, h6 = f"{hit['hit1']}/{n}", f"{hit['hit3']}/{n}", f"{hit['hit6']}/{n}"
    mrr = f"{hit['mrr'] / n:.3f}" if n else "-"
    miss = n - hit["hit6"]
    acc = f"{correct}/{judged}（{correct / judged:.0%}）"
    keep = f"{keep_after_rerank}/{keep_n}" if keep_n else "-"
    cite_acc = f"{cite_hit}/{cite_den}（{cite_hit / cite_den:.0%}）" if cite_den else "-"
    cite_rate = f"{cite_any}/{cite_den_all}" if cite_den_all else "-"
    avg = lambda key: f"{sum(lat[key]) / len(lat[key]):.1f} 秒" if lat[key] else "-"
    model_slug = f"{rag_lib.LOCAL_EMBED_MODEL.split('/')[-1]}-{rag_lib.LLM_MODEL}"
    today = date.today().isoformat()

    lines = [
        f"# paper-qa 离线评测报告（{today} · 嵌入模型 {model_slug}）",
        "",
        f"- 评测集：[data/评测集.json](../data/评测集.json)，共 {len(test_set)} 题，"
        f"覆盖 5 篇论文 + {refuse_n} 道拒答题（论文中无答案）；每题标注正确页码，出题后已程序化自检",
        f"- 链路：混合检索 top-6（论文名自动限定 + 跨语言双语查询）→ {rag_lib.RERANK_MODEL} 精排 top-3 → {rag_lib.LLM_MODEL} 生成（句末强制 [第X页]）",
        "",
        "## 一、检索质量（页级：命中 = 预期论文 + 正确页码的段进入前 k）",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| Hit@1 | {h1} |",
        f"| Hit@3 | {h3} |",
        f"| Hit@6 | {h6} |",
        f"| 漏检题数（前 6 名未找到正确页） | {miss} |",
        f"| MRR | {mrr} |",
        "",
        "## 二、端到端质量",
        "",
        f"| 指标 | 数值 |",
        "|---|---|",
        f"| 答案正确率（LLM 判分） | {acc} |",
        f"| 引用准确率（答对的题中，[第X页] 命中正确页码） | {cite_acc} |",
        f"| 引用产生率（有页码的题中，回答带引用的比例） | {cite_rate} |",
        f"| 精排保留率（正确段仍在 top-3 的比例） | {keep} |",
        f"| 平均时延：检索 {avg('retrieve')} / 精排 {avg('rerank')} / 生成 {avg('generate')} / 判分 {avg('judge')} |",
        "",
        "## 三、逐题明细（rank = 正确页段的检索名次，✗ = 未进入前 6）",
        "",
        "| # | 问题 | rank | 判分 | 引用页 |",
        "|---|---|---|---|---|",
        *rows,
        "",
    ]
    report_path = f"docs/评测报告-{model_slug}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    detail_path = f"docs/评测明细-{model_slug}.json"
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2)

    print(f"\n========== 评测汇总 ==========")
    print(f"Hit@1 {h1}   Hit@3 {h3}   Hit@6 {h6}   MRR {mrr}   漏检 {miss}")
    print(f"答案正确率 {acc}   引用准确率 {cite_acc}   引用产生率 {cite_rate}   精排保留率 {keep}")
    print(f"平均时延: 检索 {avg('retrieve')} / 精排 {avg('rerank')} / 生成 {avg('generate')}")
    print(f"\n报告已写入 {report_path}；逐题明细（含裁判理由）已写入 {detail_path}")


if __name__ == "__main__":
    main()
