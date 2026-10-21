# -*- coding: utf-8 -*-
"""合并 L1–L8 与新增 4 臂的语域矩阵 → register_all.json，并重跑 E46（n≈11）。"""
import json
import pathlib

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
    reg = json.loads(pathlib.Path("results/e29_checkpoint_register/L1_L8_register.json").read_text(encoding="utf-8"))
    rows = []
    for f in ("extra_arms.jsonl", "extra_arms2.jsonl", "extra_arms3.jsonl"):
        fp = pathlib.Path("results/e29_checkpoint_register") / f
        if fp.exists():
            rows += [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        reg.setdefault(r["arm"], {})[r["probe"]] = score(r.get("text", ""))
    out = pathlib.Path("results/e29_checkpoint_register/register_all.json")
    out.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    print("arms:", sorted(reg, key=lambda a: int(a[1:])), "→", out)


if __name__ == "__main__":
    main()
