"""一条命令跑完所有"有 key 的"厂商，并自动做任务对齐比较。

用法：
    python scripts/run_api_all.py --tasks 12          # 跑所有环境变量里存在的 key
    python scripts/run_api_all.py --tasks 12 --only openai,zhipu
    python scripts/run_api_all.py --check             # 只验证 key + 列模型

行为：
- 从 configs/providers.yaml 读 provider 配置；
- 只对"环境变量存在"的 provider 调 experiments/api_blackbox.py；
- 最后调 scripts/api_compare.py，把各运行对齐到共同任务再比较。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _resolve(env_name: str) -> str | None:
    """环境变量优先；否则读 ~/.dsh/.credentials.yaml 的 refs（不打印）。"""
    if os.environ.get(env_name):
        return os.environ[env_name]
    p = Path.home() / ".dsh" / ".credentials.yaml"
    if p.exists():
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return (d.get("refs") or {}).get(env_name)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=12)
    ap.add_argument("--only", default=None, help="逗号分隔的 provider 列表")
    ap.add_argument("--check", action="store_true", help="只验证凭据")
    ap.add_argument("--config", default=str(ROOT / "configs" / "providers.yaml"))
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["providers"]
    only = set(args.only.split(",")) if args.only else None

    ran = []
    for name, spec in cfg.items():
        if only and name not in only:
            continue
        env_name = spec["env"]
        key = _resolve(env_name)
        if not key:
            print(f"[skip] {name}: 缺少 {env_name}（环境变量与 ~/.dsh refs 都没有）")
            continue
        child_env = {**os.environ, env_name: key}
        models = spec.get("models") or []
        for model in models:
            cmd = [
                PY, str(ROOT / "experiments" / "api_blackbox.py"),
                "--provider", name,
                "--base-url", spec["base_url"],
                "--model", model,
                "--tag", f"{name}-{model.replace('/', '_')}",
            ]
            if args.check:
                cmd.append("--check")
            else:
                cmd += ["--tasks", str(args.tasks)]
                if spec.get("light"):
                    cmd.append("--light")
                if spec.get("sleep"):
                    cmd += ["--sleep", str(spec["sleep"])]
                if spec.get("max_tokens"):
                    cmd += ["--max-tokens", str(spec["max_tokens"])]
                if spec.get("native"):
                    cmd.append("--native")
            print("[run]", " ".join(cmd[:8]), "..." if len(cmd) > 8 else "")
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", env=child_env)
            tail = (r.stdout or "").strip().splitlines()[-3:]
            print(f"   rc={r.returncode} " + " | ".join(tail))
            if r.returncode != 0:
                print("   stderr:", (r.stderr or "")[-300:])
            ran.append((name, model, r.returncode))

    if not args.check and ran:
        r = subprocess.run([PY, str(ROOT / "scripts" / "api_compare.py")],
                           capture_output=True, text=True, encoding="utf-8", errors="ignore")
        print(r.stdout[-2000:])
        if r.returncode != 0:
            print("compare stderr:", (r.stderr or "")[-500:])

    print("\n完成：", ", ".join(f"{n}/{m}(rc={rc})" for n, m, rc in ran) or "没有可用的 key")


if __name__ == "__main__":
    main()
