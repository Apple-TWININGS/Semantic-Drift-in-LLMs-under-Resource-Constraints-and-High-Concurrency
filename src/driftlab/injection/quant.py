"""数值精度干预（因素 3 / 4 / 9 → 变量 x_2）。

三条可独立开关的"创伤"通道，都作用在真实前向里、而不是在输出上加噪声：

1. `weight_bits`  ：q/k/v/o（可选 mlp）权重按 per-channel 对称量化到 INT8/INT4；
2. `act_man_bits` ：q/k 投影**激活**按尾数截断（fp8-e4m3 ≈ 3 bit，bf16 = 7 bit，
                    fp16 = 10 bit）——这是真实加速算子（FP8 attention kernel）
                    对 QK^T 输入所做的舍入，等价于给注意力分数注入误差；
3. `kv_bits`      ：K/V 按 head 做 INT8 量化，模拟 KV Cache 量化部署。

全部实现为"fake quant"（量化后立刻反量化回 fp32），因此不需要专用硬件，
CPU 上可以精确复现，且改动可逆（退出上下文管理器后权重逐位还原）。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

import torch


# --------------------------------------------------------------------------- #
# 量化原语（纯 tensor 运算，无 dtype 依赖，可单测）
# --------------------------------------------------------------------------- #
def quantize_int(t: torch.Tensor, bits: int, dim: int = -1) -> torch.Tensor:
    """对称 per-channel 量化（沿 dim 取 absmax），返回反量化后的浮点张量。"""
    if bits >= 32:
        return t
    qmax = float(2 ** (bits - 1) - 1)
    amax = t.abs().amax(dim=dim, keepdim=True).clamp_min(1e-12)
    scale = amax / qmax
    return (torch.round(t / scale).clamp(-qmax, qmax)) * scale


def quantize_mantissa(t: torch.Tensor, man_bits: int) -> torch.Tensor:
    """按尾数位宽做 round-to-nearest 舍入（保留指数范围，不引入溢出）。

    等价于把每个元素写成 1.xxx * 2^e 后只保留 man_bits 位小数。
    """
    if man_bits >= 23:
        return t
    ax = t.abs().clamp_min(1e-30)
    exponent = torch.floor(torch.log2(ax))
    step = torch.pow(2.0, exponent - man_bits)
    return torch.round(t / step) * step


def relative_error(orig: torch.Tensor, quant: torch.Tensor) -> float:
    denom = orig.norm().clamp_min(1e-12)
    return float(((quant - orig).norm() / denom).item())


# --------------------------------------------------------------------------- #
# 配方
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class QuantRecipe:
    """一次"加速算子创伤"的完整描述。"""

    name: str = "fp32"
    weight_bits: int | None = None
    weight_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    act_man_bits: int | None = None
    act_targets: tuple[str, ...] = ("q_proj", "k_proj")
    kv_bits: int | None = None

    @property
    def is_noop(self) -> bool:
        return (
            self.weight_bits is None
            and self.act_man_bits is None
            and self.kv_bits is None
        )


RECIPES: dict[str, QuantRecipe] = {
    "fp32": QuantRecipe("fp32"),
    "fp16": QuantRecipe("fp16", act_man_bits=10, act_targets=("q_proj", "k_proj")),
    "bf16": QuantRecipe("bf16", act_man_bits=7, act_targets=("q_proj", "k_proj")),
    "fp8_e4m3": QuantRecipe(
        "fp8_e4m3", act_man_bits=3, act_targets=("q_proj", "k_proj")
    ),
    "fp8_e5m2": QuantRecipe(
        "fp8_e5m2", act_man_bits=2, act_targets=("q_proj", "k_proj")
    ),
    "w_int8": QuantRecipe("w_int8", weight_bits=8),
    "w_int4": QuantRecipe("w_int4", weight_bits=4),
    # 通道对照：同样 4 bit，一个只污染 QK^T（进 softmax 的指数通道），一个只污染 V/O（softmax 之后）
    "qk_int4": QuantRecipe("qk_int4", weight_bits=4, weight_targets=("q_proj", "k_proj")),
    "vo_int4": QuantRecipe("vo_int4", weight_bits=4, weight_targets=("v_proj", "o_proj")),
    "kv_int8": QuantRecipe("kv_int8", kv_bits=8),
    "kv_int4": QuantRecipe("kv_int4", kv_bits=4),
    "fp8_kv_int8": QuantRecipe(
        "fp8_kv_int8", act_man_bits=3, kv_bits=8
    ),
    "w4a4": QuantRecipe("w4a4", weight_bits=4, act_man_bits=3),
}


def _named_linears(model: torch.nn.Module, suffixes: Sequence[str]) -> list[tuple[str, torch.nn.Linear]]:
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and any(name.endswith(s) for s in suffixes):
            out.append((name, mod))
    return out


@contextmanager
def apply_quant(model: torch.nn.Module, recipe: QuantRecipe) -> Iterator[dict[str, float]]:
    """在 with 块内让模型"降精度"，退出时逐位还原。

    Yields:
        stats: {"weight_rel_err": float, ...} 供回归使用的**实测**扰动幅度
    """
    stats: dict[str, float] = {
        "weight_rel_err": 0.0,
        "act_rel_err": 0.0,
        "kv_rel_err": 0.0,
        # 拆分：误差是否进入 softmax 的指数通道，比误差幅度本身更重要
        "w_qk_rel_err": 0.0,
        "w_vo_rel_err": 0.0,
    }
    backups: list[tuple[torch.nn.Linear, torch.Tensor]] = []
    act_handles = []
    act_err_samples: list[float] = []
    kv_err_samples: list[float] = []

    try:
        if recipe.weight_bits is not None:
            targets = _named_linears(model, recipe.weight_targets)
            errs = []
            qk_errs, vo_errs = [], []
            for mod_name, mod in targets:
                orig = mod.weight.detach().clone()
                backups.append((mod, orig))
                q = quantize_int(orig.float(), recipe.weight_bits, dim=1).to(orig.dtype)
                err = relative_error(orig.float(), q.float())
                errs.append(err)
                # q/k 投影的权重误差会进入 QK^T 的指数通道；v/o 不会
                if mod_name.endswith(("q_proj", "k_proj")):
                    qk_errs.append(err)
                elif mod_name.endswith(("v_proj", "o_proj")):
                    vo_errs.append(err)
                with torch.no_grad():
                    mod.weight.copy_(q)
            stats["weight_rel_err"] = float(sum(errs) / max(1, len(errs)))
            stats["w_qk_rel_err"] = float(sum(qk_errs) / len(qk_errs)) if qk_errs else 0.0
            stats["w_vo_rel_err"] = float(sum(vo_errs) / len(vo_errs)) if vo_errs else 0.0

        if recipe.act_man_bits is not None:
            man_bits = int(recipe.act_man_bits)

            def hook(mod, args, output):
                if not isinstance(output, torch.Tensor):
                    return None
                q = quantize_mantissa(output, man_bits)
                act_err_samples.append(relative_error(output, q))
                return q

            for _, mod in _named_linears(model, recipe.act_targets):
                act_handles.append(mod.register_forward_hook(hook))
            stats["act_rel_err"] = 0.0  # 前向结束后回填

        if recipe.kv_bits is not None:
            kv_bits = int(recipe.kv_bits)

            def kv_hook(mod, args, output):
                if not isinstance(output, torch.Tensor):
                    return None
                q = quantize_int(output, kv_bits, dim=-1)
                kv_err_samples.append(relative_error(output, q))
                return q

            for suffix in ("k_proj", "v_proj"):
                for _, mod in _named_linears(model, (suffix,)):
                    act_handles.append(mod.register_forward_hook(kv_hook))

        yield stats
    finally:
        for mod, orig in backups:
            with torch.no_grad():
                mod.weight.copy_(orig)
        for h in act_handles:
            h.remove()
        if act_err_samples:
            stats["act_rel_err"] = float(sum(act_err_samples) / len(act_err_samples))
        if kv_err_samples:
            stats["kv_rel_err"] = float(sum(kv_err_samples) / len(kv_err_samples))


def recipe_by_name(name: str) -> QuantRecipe:
    if name not in RECIPES:
        raise KeyError(f"未知配方 {name!r}，可用：{sorted(RECIPES)}")
    return RECIPES[name]
