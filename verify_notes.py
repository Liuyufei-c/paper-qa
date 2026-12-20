"""verify_notes.py —— 笔记引用核对：把 notes/*.md 里每句的 [第X页] 对照 PDF 原文验证。

原理：把句子切成关键词（中文二字组 + 英文词 + 数字），看引用页的原文能覆盖多少。
LLM 生成笔记会改写原文，重合度天然不到 100%，这里只揪低分句（<0.3 打 ⚠）供人工复核。
用法:python verify_notes.py [论文名关键词，可省]
"""
import glob
import os
import re
import sys
import unicodedata

import pymupdf


def norm(t):
    """统一全角/半角与大小写：余凯那篇 PDF 是旧版全角排印（Ｈｉｎｔｏｎ），不归一化会全错。"""
    return unicodedata.normalize("NFKC", t).lower()


def tokens_of(text):
    toks = set(re.findall(r"[a-z0-9]+", norm(text)))
    for seg in re.findall(r"[\u4e00-\u9fff]+", norm(text)):
        if len(seg) == 1:
            toks.add(seg)
        else:
            toks.update(seg[i:i + 2] for i in range(len(seg) - 1))
    return toks


def ascii_tokens_of(text):
    """只取数字与英文词：跨语言核对（中文笔记 vs 英文原文）时中文二字组无效，靠这个。"""
    return set(re.findall(r"[a-z0-9]+", norm(text)))


pdfs = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob("papers/*.pdf")}
_cache = {}


def page_text(stem, page_no):
    key = (stem, page_no)
    if key not in _cache:
        doc = pymupdf.open(pdfs[stem])
        _cache[key] = norm(doc.load_page(page_no - 1).get_text() if page_no <= doc.page_count else "")
        doc.close()
    return _cache[key]


CITE = re.compile(r"\[第(\d+)页\]")


def check_note(note_path):
    stem = os.path.splitext(os.path.basename(note_path))[0]
    if stem not in pdfs:
        return
    lines = open(note_path, encoding="utf-8").read().splitlines()
    rows = []
    for ln in lines:
        cites = [int(m) for m in CITE.findall(ln)]
        if not cites:
            continue
        body = CITE.sub(" ", ln).strip("-#* ")
        if len(body) < 20:
            continue
        pool = " ".join(page_text(stem, p) for p in set(cites))
        toks = tokens_of(body)
        cov = sum(1 for t in toks if t in pool) / len(toks) if toks else 0
        atoks = ascii_tokens_of(body)
        acov = sum(1 for t in atoks if t in pool) / len(atoks) if atoks else 1.0
        rows.append((cov, acov, sorted(set(cites)), body[:70]))
    # 排序键：跨语言场景（中文笔记对英文原文）看 ASCII 重合；同语言看全 token 重合
    lang = "en" if not any(re.findall(r"[\u4e00-\u9fff]", page_text(stem, 1)[:2000])) else "zh"
    rows.sort(key=lambda r: r[1] if lang == "en" else r[0])
    bad = [r for r in rows if (r[1] if lang == "en" else r[0]) < 0.3]
    print(f"\n===== {stem} ({'EN 原文,看数字/专名' if lang == 'en' else '中文原文'}) =====  含引用句 {len(rows)} 条,⚠ 低重合 {len(bad)} 条")
    for cov, acov, cites, body in rows[:5]:
        print(f"  ⚠ 全{cov:.0%}/ascii{acov:.0%} | {cites} | {body}…")
    if len(rows) > 5:
        covs = [r[1] if lang == "en" else r[0] for r in rows]
        print(f"  其余最低 {min(covs[5:]):.0%} / 平均 {sum(covs)/len(covs):.0%}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    keyword = sys.argv[1] if len(sys.argv) > 1 else ""
    for f in sorted(glob.glob("notes/*.md")):
        if keyword in f:
            check_note(f)


if __name__ == "__main__":
    main()
