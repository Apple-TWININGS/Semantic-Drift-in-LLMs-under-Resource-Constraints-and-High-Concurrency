"""所有实验脚本的公共引导：路径、配置、模型单例（支持多模型）。"""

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

from driftlab.config import Config, ModelConfig, load_config  # noqa: E402

CONFIG: Config = load_config(REPO_ROOT / "configs" / "default.yaml")
_BUNDLES: dict[str, object] = {}


def get_bundle(model: str | None = None, dtype: str | None = None):
    """懒加载 + 进程内复用（按模型名缓存）。

    Args:
        model: HF 模型名；None 用 configs/default.yaml 里的默认模型。
        dtype: 覆盖配置里的 dtype（例如跨模型对照时统一用 fp32）。
    """
    from driftlab.models import load_model, set_determinism

    name = model or CONFIG.model.name
    key = f"{name}|{dtype or CONFIG.model.dtype}"
    if key in _BUNDLES:
        return _BUNDLES[key]

    spec = ModelConfig(
        name=name,
        dtype=dtype or CONFIG.model.dtype,
        attn_implementation="eager",
        device=CONFIG.model.device,
        local_files_only=CONFIG.model.local_files_only,
    )
    set_determinism(CONFIG.run.seed, CONFIG.run.threads)
    t0 = time.time()
    bundle = load_model(spec, threads=CONFIG.run.threads)
    bundle.info["load_seconds"] = round(time.time() - t0, 2)
    print(f"[model] {bundle.info}", flush=True)
    _BUNDLES[key] = bundle
    return bundle


def results_path(*parts: str) -> Path:
    return CONFIG.run.path(*parts)


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
