"""所有实验脚本的公共引导：路径、配置、模型单例。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from driftlab.config import Config, load_config  # noqa: E402

CONFIG: Config = load_config(REPO_ROOT / "configs" / "default.yaml")
_BUNDLE = None


def get_bundle():
    """懒加载 + 进程内复用：加载 0.5B 也要 ~7s，别每个实验都付一次。"""
    global _BUNDLE
    if _BUNDLE is None:
        from driftlab.models import load_model
        from driftlab.models import set_determinism

        set_determinism(CONFIG.run.seed, CONFIG.run.threads)
        t0 = time.time()
        _BUNDLE = load_model(CONFIG.model, threads=CONFIG.run.threads)
        _BUNDLE.info["load_seconds"] = round(time.time() - t0, 2)
        print(f"[model] {_BUNDLE.info}", flush=True)
    return _BUNDLE


def results_path(*parts: str) -> Path:
    return CONFIG.run.path(*parts)


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
