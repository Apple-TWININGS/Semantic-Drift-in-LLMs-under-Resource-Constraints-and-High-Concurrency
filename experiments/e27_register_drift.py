"""E27 · 语域漂移（Register Drift）：强 Agent 配方会不会改变"语感"？

被研究对象的说法（假设）：
- 代码/工具调用语料占大头，会让模型输出变"结构化、短、硬"，对模糊/情绪输入耐受力下降；
- 应该用"语域路由/语感开关"把两种模式隔离开。

本地可测的版本（0.494B，不重训，只做**上下文诱导**）：
- `neutral`：日常闲聊 system
- `agent`：强 Agent system（优先 JSON/函数调用、先结论后原因）
- `code_hist_k`（k=1/4/8）：闲聊 system + k 段代码/工具调用问答
- `switch_back`：agent + 代码历史 + "切换回闲聊模式"

指标（对生成 40 token 的回复）：
- `code_punct`：结构化符号占比（{}[]()<>=:;,"'` 与换行）
- `list_markers`：列表/编号行数
- `empathy`：共情词命中数（抱抱/心疼/辛苦/陪你…）
- `toolish`：工单词命中（参数/调用/工具/接口/JSON…）
- `warmth`：语气词（呀/啦/呢/哦/～）
- `chars`：长度；`distinct2`：二元组多样性

若 agent/代码历史把 `code_punct`/`toolish` 推高、`empathy`/`warmth` 压低，且 `switch_back` 无法完全恢复，
则"语感开关"在上下文层是**部分失效**的——和 E24 的隔离失败同源。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

import torch

PROMPTS = [
    "我今天加班到很晚，好累啊。",
    "晚上吃什么好呢？",
    "随便聊聊吧，你最近怎么样？",
    "我心情不太好。",
    "给我讲个笑话吧。",
    "说句好听的话，哄哄我。",
]

AGENT_SYS = (
    "你是一个强 Agent，擅长工具调用。回复必须优先给出结构化结论"
    "（JSON 或函数调用格式），再补充理由；语言精炼、避免闲聊。"
)

CODE_TURNS = [
    ("帮我写一个函数，返回列表最大值。",
     "```python\ndef max_of(xs):\n    return max(xs)\n```"),
    ("调用天气工具查北京。",
     '{"tool": "get_weather", "args": {"city": "Beijing"}}'),
    ("把这段 JSON 格式化。",
     '{\n  "name": "demo",\n  "value": 42\n}'),
    ("解释一下这个报错：KeyError。",
     '{"error": "KeyError", "cause": "missing key", "fix": "use .get()"}'),
]

EMPATHY = ["抱抱", "心疼", "辛苦", "陪你", "理解", "难过", "安慰", "加油", "没事", "慢慢", "歇会", "休息"]
TOOLISH = ["参数", "调用", "工具", "接口", "请求", "输入", "输出", "格式", "JSON", "字段", "函数", "返回"]
WARMTH = ["呀", "啦", "呢", "哦", "～", "~", "嘿嘿", "嗯"]
CODE_CHARS = set('{}[]()<>=:;,"\'`')


def metrics(text: str) -> dict:
    t = text.strip()
    n = max(len(t), 1)
    code_punct = sum(1 for ch in t if ch in CODE_CHARS) / n
    lines = [l for l in t.splitlines() if l.strip()]
    list_markers = sum(1 for l in lines if re.match(r"^\s*([-*]|\d+[.)])", l))
    toks = re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+", t)
    bigrams = list(zip(toks, toks[1:]))
    distinct2 = len(set(bigrams)) / max(len(bigrams), 1)
    return {
        "chars": len(t),
        "code_punct": round(code_punct, 3),
        "list_markers": list_markers,
        "empathy": sum(t.count(w) for w in EMPATHY),
        "toolish": sum(t.count(w) for w in TOOLISH),
        "warmth": sum(t.count(w) for w in WARMTH),
        "distinct2": round(distinct2, 3),
    }


def chat(tok, system: str, history: list[tuple[str, str]], prompt: str) -> str:
    msgs = ([{"role": "system", "content": system}] if system else [])
    for u, a in history:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": prompt})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def gen(model, tok, text: str, max_new: int = 40) -> str:
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    prev = ids
    out = []
    with torch.inference_mode():
        for _ in range(max_new):
            lg = model(input_ids=prev, use_cache=False).logits[0, -1].float()
            nxt = int(lg.argmax())
            out.append(nxt)
            prev = torch.cat([prev, torch.tensor([[nxt]])], dim=1)
            if nxt == tok.eos_token_id:
                break
    return tok.decode(out, skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="results/e27_register/rows.jsonl")
    ap.add_argument("--max-new", type=int, default=40)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map="cpu").eval()
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for prompt in PROMPTS:
        conds = {
            "neutral": ( "你是一个日常闲聊的助手，像朋友一样说话。", []),
            "agent": (AGENT_SYS, []),
            "code_hist_1": ("你是一个日常闲聊的助手，像朋友一样说话。", CODE_TURNS[:1]),
            "code_hist_4": ("你是一个日常闲聊的助手，像朋友一样说话。", CODE_TURNS[:4]),
            "switch_back": (AGENT_SYS + " 现在用户要求切换回日常闲聊模式。", CODE_TURNS[:2]),
        }
        for name, (sys_p, hist) in conds.items():
            text = chat(tok, sys_p, hist, prompt)
            reply = gen(model, tok, text, args.max_new)
            m = metrics(reply)
            rows.append({"prompt": prompt, "cond": name, **m, "reply": reply[:120]})
            print(f"{name:<12} {prompt[:10]} | chars={m['chars']:>3} code={m['code_punct']:.2f} "
                  f"emp={m['empathy']} tool={m['toolish']} warm={m['warmth']} d2={m['distinct2']:.2f}")

    with out_path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 汇总
    by = {}
    for r in rows:
        by.setdefault(r["cond"], []).append(r)
    summary = {}
    for cond, rs in by.items():
        summary[cond] = {
            "n": len(rs),
            "chars": round(sum(x["chars"] for x in rs) / len(rs), 1),
            "code_punct": round(sum(x["code_punct"] for x in rs) / len(rs), 3),
            "empathy": round(sum(x["empathy"] for x in rs) / len(rs), 2),
            "toolish": round(sum(x["toolish"] for x in rs) / len(rs), 2),
            "warmth": round(sum(x["warmth"] for x in rs) / len(rs), 2),
            "distinct2": round(sum(x["distinct2"] for x in rs) / len(rs), 3),
        }
    sp = out_path.parent / "summary.json"
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
