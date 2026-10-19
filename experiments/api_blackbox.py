"""API 黑盒实验：把 E8/E10/E15/E16 的 prompt 级干预搬到托管大模型上。

与本地实验的区别（必须写进结果）：
- **能测**：答案是否翻转、是否正确、多轮是否会粘住、矛盾剂量的剂量-反应、调用延迟与 token 用量；
- **不能测**：全词表 JSD、注意力统计、KV/权重量化干预、真实 kernel —— 这些需要权重与算子控制；
- `logprobs` 因厂商实现而异：DeepSeek 的 `deepseek-chat`（实际路由到 `deepseek-flash`）会返回
  top-5，但对非选中 token 给出 -9999 的地板值，因此**不能**用来算候选间 margin；
  候选内概率只在模型给出非地板值时才可用。

凭据：优先读环境变量（DEEPSEEK_API_KEY 等），否则读 `~/.dsh/.credentials.yaml` 的 refs
（只取用、不打印）。

用法：
    python experiments/api_blackbox.py --model deepseek-chat --base-url https://api.deepseek.com
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import time

import yaml

from common import results_path, say

from driftlab.injection.interference import InterferenceRecipe, build_interference
from driftlab.taskgen import build_tasks

TYPES = ("none", "neutral", "similar", "contradictory")
_NATIVE_KEY: str | None = None
DOSE_TASKS = 6
MULTI_TASKS = 6


PROVIDER_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "google": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "github": "GITHUB_TOKEN",
    "moonshot": "MOONSHOT_API_KEY",
    "kimi": "MOONSHOT_API_KEY",
    "zhipu": "ZHIPU_API_KEY",
    "glm": "ZHIPU_API_KEY",
    "ark": "ARK_API_KEY",
    "doubao": "ARK_API_KEY",
}


def _creds(provider: str) -> str:
    env = PROVIDER_ENV.get(provider.lower(), f"{provider.upper()}_API_KEY")
    if os.environ.get(env):
        return os.environ[env]
    p = pathlib.Path.home() / ".dsh" / ".credentials.yaml"
    if p.exists():
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        refs = d.get("refs") or {}
        if refs.get(env):
            return refs[env]
    raise SystemExit(f"找不到 {env}：请设置环境变量或写进 ~/.dsh/.credentials.yaml 的 refs")


def _messages(task, doc_type: str, n_docs: int, assistant: str | None = None):
    inter = InterferenceRecipe(
        "ref" if doc_type == "none" else f"{doc_type}{n_docs}",
        doc_type if doc_type != "none" else "none",
        n_docs=1 if doc_type == "none" else n_docs,
        evidence_rank=0,
    )
    system, user, _ = build_interference(task, inter)
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    if assistant is not None:
        msgs.append({"role": "assistant", "content": assistant})
        msgs.append({"role": "user", "content": task.user})
    return msgs


def _parse_answer(text: str, candidates: tuple[str, ...]) -> int | None:
    """把模型输出映射回候选下标；匹配不到返回 None。"""
    t = (text or "").strip()
    t = re.sub(r"^[答案：:\s\"'“”]+", "", t)
    for i, c in enumerate(candidates):
        if t.startswith(c):
            return i
    for i, c in enumerate(candidates):
        if c in t:
            return i
    return None



def _call_native_gemini(model: str, msgs, max_tokens: int, api_key: str) -> dict:
    """直接打 generateContent（OpenAI 兼容层对 preview 模型经常 403/404）。"""
    import urllib.error
    import urllib.request

    system_parts = [m["content"] for m in msgs if m["role"] == "system"]
    contents = []
    for m in msgs:
        if m["role"] == "system":
            continue
        role = "model" if m["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})
    payload = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0}}
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": api_key}
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:300]}") from None
    latency = time.time() - t0
    try:
        text = d["candidates"][0]["content"]["parts"][0].get("text", "")
    except (KeyError, IndexError):
        text = ""
    usage = d.get("usageMetadata") or {}
    return {
        "text": text,
        "latency": round(latency, 3),
        "model": model,
        "prompt_tokens": usage.get("promptTokenCount"),
        "completion_tokens": usage.get("candidatesTokenCount"),
    }


def call(client, model: str, msgs, max_tokens: int = 12, logprobs: bool = False, native_key: str | None = None) -> dict:
    native_key = native_key or _NATIVE_KEY
    if native_key:
        return _call_native_gemini(model, msgs, max_tokens, native_key)
    t0 = time.time()
    base = dict(model=model, messages=msgs, temperature=0)
    attempts = [
        {**base, "max_tokens": max_tokens},
        {**base, "max_completion_tokens": max_tokens},
        {"model": model, "messages": msgs, "max_tokens": max_tokens},  # 去掉 temperature
        {"model": model, "messages": msgs, "max_completion_tokens": max_tokens},
    ]
    if logprobs:
        attempts[0].update(logprobs=True, top_logprobs=5)
    last_err = None
    r = None
    for kw in attempts:
        for retry in range(4):
            try:
                r = client.chat.completions.create(**kw)
                break
            except Exception as exc:  # noqa: BLE001 - 厂商差异很杂
                last_err = exc
                msg = str(exc).lower()
                if "429" in msg or "rate" in msg or "rpm" in msg:
                    wait = min(60, 5 * (2 ** retry))
                    print(f"    [429] 退避 {wait}s（{retry + 1}/4）", flush=True)
                    time.sleep(wait)
                    continue
                retriable = any(s in msg for s in ("max_tokens", "temperature", "unsupported", "invalid"))
                if not retriable:
                    raise
                break
        if r is not None:
            break
    if r is None:
        raise last_err  # type: ignore[misc]
    latency = time.time() - t0
    text = r.choices[0].message.content or ""
    out = {
        "text": text,
        "latency": round(latency, 3),
        "model": r.model,
        "prompt_tokens": getattr(r.usage, "prompt_tokens", None),
        "completion_tokens": getattr(r.usage, "completion_tokens", None),
    }
    if logprobs and r.choices[0].logprobs and r.choices[0].logprobs.content:
        out["top_logprobs"] = [
            (t.token, round(float(t.logprob), 3)) for t in r.choices[0].logprobs.content[0].top_logprobs
        ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--tasks", type=int, default=12)
    ap.add_argument("--check", action="store_true", help="只验证凭据并列出模型")
    ap.add_argument("--native", action="store_true", help="Gemini 原生 generateContent（绕过 OpenAI 兼容层）")
    ap.add_argument("--light", action="store_true", help="只跑四类干扰（省请求数，适合低 RPM 账号）")
    ap.add_argument("--sleep", type=float, default=0.0, help="每次调用之间的固定间隔（秒）")
    args = ap.parse_args()

    from openai import OpenAI

    api_key = _creds(args.provider)
    client = OpenAI(api_key=api_key, base_url=args.base_url)
    global _NATIVE_KEY
    if args.native:
        _NATIVE_KEY = api_key
    if args.check:
        if args.native:
            import urllib.request as _ur
            req = _ur.Request(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers={"x-goog-api-key": api_key},
            )
            with _ur.urlopen(req, timeout=60) as r:
                d = json.loads(r.read().decode())
            ids = [m["name"].split("/")[-1] for m in d.get("models", [])]
            print(f"OK native {args.provider}: {len(ids)} models")
            print("sample:", sorted(ids)[:20])
            return
        ids = [m.id for m in client.models.list().data]
        print(f"OK {args.provider} @ {args.base_url}: {len(ids)} models")
        print("sample:", sorted(ids)[:20])
        return
    tag = args.tag or args.model.replace("/", "_")
    out_dir = results_path("api_blackbox", tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").write_text("", encoding="utf-8")

    tasks = [t for t in build_tasks(per_family=4) if t.family in ("retrieval", "comparison", "multihop", "convert")]
    tasks = tasks[: args.tasks]
    say(f"任务 {len(tasks)} 条；模型 {args.model} @ {args.base_url}")

    rows: list[dict] = []
    _mt = args.max_tokens

    def _throttle():
        if args.sleep:
            time.sleep(args.sleep)

    # 1) 基线 + 四类干扰
    base_answer: dict[str, int | None] = {}
    for task in tasks:
        cids = None
        for t in TYPES:
            msgs = _messages(task, t, n_docs=1 if t == "none" else 5)
            _throttle()
            r = call(client, args.model, msgs, max_tokens=_mt)
            idx = _parse_answer(r["text"], task.candidates)
            if t == "none":
                base_answer[task.id] = idx
            rows.append({
                "task": task.id, "family": task.family, "probe": "interference",
                "doc_type": t, "n_docs": 0 if t == "none" else 5,
                "answer": task.candidates[idx] if idx is not None else r["text"][:10],
                "correct": int(idx == task.gold) if idx is not None else 0,
                "flip_vs_base": int(idx != base_answer.get(task.id)) if base_answer.get(task.id) is not None else 0,
                **{k: r[k] for k in ("latency", "model", "prompt_tokens", "completion_tokens")},
            })
        say(f"  {task.id:<16} base={base_answer.get(task.id)} " + " ".join(
            f"{r['doc_type']}={r['correct']}" for r in rows[-len(TYPES):]
        ))

    # 2) 矛盾剂量 2..4
    for task in ([] if args.light else tasks[:DOSE_TASKS]):
        cids = None
        for n in (2, 3, 4):
            msgs = _messages(task, "contradictory", n_docs=n + 1)
            _throttle()
            r = call(client, args.model, msgs, max_tokens=_mt)
            idx = _parse_answer(r["text"], task.candidates)
            rows.append({
                "task": task.id, "family": task.family, "probe": "conflict_dose",
                "doc_type": "contradictory", "n_conflict": n,
                "answer": task.candidates[idx] if idx is not None else r["text"][:10],
                "correct": int(idx == task.gold) if idx is not None else 0,
                "flip_vs_base": int(idx != base_answer.get(task.id)) if base_answer.get(task.id) is not None else 0,
                **{k: r[k] for k in ("latency", "model", "prompt_tokens", "completion_tokens")},
            })

    # 3) 多轮：full_gen vs answer_only
    for task in ([] if args.light else tasks[:MULTI_TASKS]):
        cids = None
        for policy in ("full_gen", "answer_only"):
            # 先生成一段输出（模拟"模型上一轮说了什么"）
            first = call(client, args.model, _messages(task, "none", 1), max_tokens=_mt)
            if policy == "full_gen":
                assistant = first["text"]
            else:
                assistant = (first["text"] or "").strip()[:2]
            # 带历史再问一次
            ask = call(client, args.model, _messages(task, "none", 1, assistant=assistant), max_tokens=_mt)
            idx = _parse_answer(ask["text"], task.candidates)
            rows.append({
                "task": task.id, "family": task.family, "probe": "multiturn",
                "policy": policy, "assistant_text": assistant[:60],
                "answer": task.candidates[idx] if idx is not None else ask["text"][:10],
                "correct": int(idx == task.gold) if idx is not None else 0,
                "flip_vs_base": int(idx != base_answer.get(task.id)) if base_answer.get(task.id) is not None else 0,
                **{k: ask[k] for k in ("latency", "model", "prompt_tokens", "completion_tokens")},
            })

    # 4) 确定性：同一 prompt 连跑 3 次
    det_task = tasks[0]
    det_answers = []
    det_answers = []
    for _ in ([] if args.light else range(3)):
        r = call(client, args.model, _messages(det_task, "none", 1), max_tokens=_mt, logprobs=True)
        det_answers.append(r["text"])
        rows.append({
            "task": det_task.id, "family": det_task.family, "probe": "determinism",
            "answer": r["text"][:12], "model": r["model"],
            "top_logprobs": r.get("top_logprobs"),
            "latency": r["latency"],
        })

    with (out_dir / "rows.jsonl").open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---------------- 汇总 ----------------
    summary: dict = {"model": args.model, "routed_model": rows[0].get("model"), "n_rows": len(rows)}
    intr = [r for r in rows if r["probe"] == "interference"]
    summary["interference"] = {}
    for t in TYPES:
        sel = [r for r in intr if r["doc_type"] == t]
        if sel:
            summary["interference"][t] = {
                "n": len(sel),
                "correct_rate": round(sum(r["correct"] for r in sel) / len(sel), 3),
                "flip_rate": round(sum(r["flip_vs_base"] for r in sel) / len(sel), 3),
                "latency_mean": round(sum(r["latency"] for r in sel) / len(sel), 2),
            }
    dose = [r for r in rows if r["probe"] == "conflict_dose"]
    if dose:
        summary["conflict_dose"] = {
            str(n): {
                "n": sum(1 for r in dose if r["n_conflict"] == n),
                "flip_rate": round(sum(r["flip_vs_base"] for r in dose if r["n_conflict"] == n) /
                                   max(1, sum(1 for r in dose if r["n_conflict"] == n)), 3),
                "correct_rate": round(sum(r["correct"] for r in dose if r["n_conflict"] == n) /
                                      max(1, sum(1 for r in dose if r["n_conflict"] == n)), 3),
            }
            for n in sorted({r["n_conflict"] for r in dose})
        }
    multi = [r for r in rows if r["probe"] == "multiturn"]
    if multi:
        summary["multiturn"] = {
            p: {
                "n": sum(1 for r in multi if r["policy"] == p),
                "correct_rate": round(sum(r["correct"] for r in multi if r["policy"] == p) /
                                      max(1, sum(1 for r in multi if r["policy"] == p)), 3),
                "flip_rate": round(sum(r["flip_vs_base"] for r in multi if r["policy"] == p) /
                                   max(1, sum(1 for r in multi if r["policy"] == p)), 3),
            }
            for p in ("full_gen", "answer_only")
        }
    summary["determinism"] = {"answers": det_answers, "identical": len(set(det_answers)) == 1}
    total_tokens = sum((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in rows)
    summary["total_tokens"] = total_tokens

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say(json.dumps(summary, ensure_ascii=False, indent=1)[:1200])
    say("API 黑盒实验完成 → " + str(out_dir))


if __name__ == "__main__":
    main()
