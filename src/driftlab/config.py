"""实验配置：模型、运行环境、网格参数。

所有配置都应能序列化进结果文件，保证"这个数字是在什么条件下测出来的"可追溯。
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelConfig:
    """被测模型。

    默认使用本地已缓存的 Qwen2.5-0.5B-Instruct：CPU 可跑、有真实的多头注意力、
    并且足够小到能在一次实验里跑几百次前向。
    """

    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dtype: str = "float32"
    attn_implementation: str = "eager"  # eager 才会把 attention 权重交出来
    device: str = "cpu"
    revision: str | None = None
    local_files_only: bool = True


@dataclass(frozen=True)
class RunConfig:
    seed: int = 20260419
    threads: int = 12
    results_dir: str = "results"
    # 单次实验中允许拼接到的最长上下文（token）；超过就截断，避免 CPU 上跑成小时级
    max_context: int = 1024
    # 注意力探针统计哪些层：None = 全部
    probe_layers: tuple[int, ...] | None = None

    def path(self, *parts: str) -> Path:
        base = Path(self.results_dir)
        if not base.is_absolute():
            base = REPO_ROOT / base
        return base.joinpath(*parts)


@dataclass(frozen=True)
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    run: RunConfig = field(default_factory=RunConfig)
    grid: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": asdict(self.model),
            "run": asdict(self.run),
            "grid": dict(self.grid),
            "env": {
                "python": os.sys.version.split()[0],
                "pid": os.getpid(),
                "cwd": str(Path.cwd()),
            },
        }


def _deep_update(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    for k, v in extra.items():
        if isinstance(v, Mapping) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path | None = None) -> Config:
    """从 YAML 读取配置；缺省字段走 dataclass 默认值。"""

    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    model = ModelConfig(**raw.get("model", {}))
    run_raw = dict(raw.get("run", {}))
    if "probe_layers" in run_raw and run_raw["probe_layers"] is not None:
        run_raw["probe_layers"] = tuple(int(i) for i in run_raw["probe_layers"])
    run = RunConfig(**run_raw)
    return Config(model=model, run=run, grid=raw.get("grid", {}))
