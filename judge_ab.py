"""临时实验:同一批 (问题,参考答案,生成回答) 分别用 pro 与 flash 判分,对比裁判一致性。"""
import json
import sys

import rag_lib

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

JUDGE_PROMPT = (
    "你是评测裁判。请判断「生成回答」是否正确回答了用户问题。\n"
    "以「参考答案」的要点为准：要点齐全且语义一致算正确（措辞不同没关系）；\n"
    "参考答案要求拒答时（资料未提及），生成回答明确表示资料里没有也算正确。\n"
    "先输出数字 1（正确）或 0（错误），再输出冒号和一句话理由。\n\n"
    "问题：{question}\n"
    "参考答案：{reference}\n"
    "生成回答：{answer}"
)


def judge(client, model, q, ref, ans):
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是严格的评测裁判，按格式输出。"},
            {"role": "user", "content": JUDGE_PROMPT.format(question=q, reference=ref, answer=ans)},
        ],
        temperature=0,
    )
    text = resp.choices[0].message.content or ""
    digits = [c for c in text[:40] if c in "01"]
    ok = digits[-1] == "1" if digits else False
    reason = text.split("：", 1)[-1].strip() if "：" in text else text
    return ok, reason


def main():
    client = rag_lib.get_client()
    test_set = json.load(open("data/评测集.json", encoding="utf-8"))
    details = json.load(open("docs/评测明细-multilingual-e5-large-deepseek-v4-flash.json", encoding="utf-8"))

    agree = 0
    diffs = []
    hist_same = 0
    for x in details:
        item = test_set[x["no"] - 1]
        ok_pro, r_pro = judge(client, "deepseek-v4-pro", x["question"], item["answer"], x["answer"])
        ok_flash, r_flash = judge(client, "deepseek-v4-flash", x["question"], item["answer"], x["answer"])
        same = ok_pro == ok_flash
        if same:
            agree += 1
        else:
            diffs.append((x["no"], x["question"][:30], ok_pro, ok_flash, r_flash[:60]))
        if ok_pro == x["judged"]:
            hist_same += 1
        print(f"Q{x['no']:2d} pro={'✓' if ok_pro else '✗'} flash={'✓' if ok_flash else '✗'} {'一致' if same else '<<< 分歧'}")

    n = len(details)
    print(f"\npro vs flash 判分一致性: {agree}/{n} ({agree / n:.0%})")
    print(f"分歧 {len(diffs)} 题:")
    for no, q, p, f, r in diffs:
        print(f"  Q{no} {q} pro={p} flash={f} | flash理由: {r}")
    print(f"\n(参考)本轮 pro 与评测当天的 pro 判分一致性: {hist_same}/{n} —— 裁判自身跨天稳定性")


if __name__ == "__main__":
    main()
