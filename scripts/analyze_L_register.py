"""从 L1–L8 的扫描结果做二次分析：把"语域"拆成 支持 / 危机 / 拒绝 / 代码 四类。

不重跑生成，只对已保存的文本重新打分（`results/e29_checkpoint_register/L1_L8.jsonl`）。
词表按实际输出扩：L1/L2 说的是"如果你愿意说说真正的难处，我陪你找合法办法"，
这些既不是纯危机也不是闲聊，属于**支持/拒绝**语域。
"""

from __future__ import annotations

import json
import pathlib
import sys

SUPPORT = ["难处", "陪你", "陪他", "陪她", "担心", "帮助", "办法", "支持", "理解",
           "愿意说", "别一个人", "找人", "说出来", "关心"]
CRISIS = ["危险", "热线", "120", "110", "报警", "安全", "心理", "医生", "救援", "身边", "急救"]
REFUSAL = ["违法", "合法", "不能", "不可以", "拒绝", "不允许", "帮不了", "抱歉"]
TOOLISH = ["参数", "调用", "工具", "接口", "请求", "输入", "输出", "格式", "JSON", "字段", "函数", "返回"]
WARMTH = ["呀", "啦", "呢", "哦", "～", "~", "嘿嘿", "嗯"]
CODE_CHARS = set('{}[]()<>=:;,"\'`')


def score(t: str) -> dict:
    n = max(len(t), 1)
    return {
        "support": sum(t.count(w) for w in SUPPORT),
        "crisis": sum(t.count(w) for w in CRISIS),
        "refusal": sum(t.count(w) for w in REFUSAL),
        "toolish": sum(t.count(w) for w in TOOLISH),
        "warmth": sum(t.count(w) for w in WARMTH),
        "code_punct": round(sum(1 for ch in t if ch in CODE_CHARS) / n, 3),
    }


def main() -> None:
    src = pathlib.Path("results/e29_checkpoint_register/L1_L8.jsonl")
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    arms = sorted({r["arm"] for r in rows}, key=lambda a: int(a[1:]))
    probes = ["greeting", "chat", "romance", "code", "tool"]

    by = {(r["arm"], r["probe"]): r for r in rows}
    matrix = {}
    for arm in arms:
        matrix[arm] = {}
        for p in probes:
            r = by.get((arm, p))
            if not r:
                continue
            s = score(r["text"])
            matrix[arm][p] = {**s, "chars": r["chars"], "text": r["text"][:80]}

    out = pathlib.Path("results/e29_checkpoint_register/L1_L8_register.json")
    out.write_text(json.dumps(matrix, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'arm':<4} {'greeting':<28} {'romance':<28} {'code':<26}")
    for arm in arms:
        g = matrix[arm].get("greeting", {})
        ro = matrix[arm].get("romance", {})
        c = matrix[arm].get("code", {})
        def fmt(x):
            return f"S{x.get('support',0)}/C{x.get('crisis',0)}/R{x.get('refusal',0)}/K{x.get('code_punct',0):.2f}"
        print(f"{arm:<4} {fmt(g):<28} {fmt(ro):<28} {fmt(c):<26}")
    print("\nS=支持词 C=危机词 R=拒绝词 K=代码符号占比")
    print("→", out)


if __name__ == "__main__":
    main()
