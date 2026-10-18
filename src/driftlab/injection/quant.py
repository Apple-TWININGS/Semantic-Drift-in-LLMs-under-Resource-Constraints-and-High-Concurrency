"""数值精度干预（因素 3 / 4 / 9 → x_2），v2：支持粒度、层、头与误差结构测量。

三条通道都可独立开关：

1. **权重**按 per-channel 对称量化（默认 q/k/v/o，可只挑 q/k 或 v/o 做通道对照）；
2. **激活**按尾数截断（Q/K 的舍入，等价于 FP8 attention kernel 的输入误差）；
3. **KV Cache** 量化，支持三种粒度与层/头定位：

   - `per_token`  ：每个 token 一个 scale（真实部署最常见）；
   - `per_channel`：每个特征通道一个 scale（跨 token 共享）；
   - `per_tensor` ：整块一个 scale（最粗糙，误差最大也最"相干"）。

   粒度不同 → 误差的**跨位置相关性**不同。这一版会同时测量：

   - `kv_err_norm`  ：误差的相对幅度 ‖e‖/‖t‖；
   - `kv_coherence` ：误差的系统性 ‖mean_t e_t‖ / mean_t‖e_t‖（1 = 所有位置同一个方向）。

   有了这两个量，才能把"精度"和"误差结构"分开，回答"到底是幅度还是相干性在起作用"。
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Sequence

import torch

LAYER_RE = re.compile(r"layers\.(\d+)\.")


# --------------------------------------------------------------------------- #
# 量化原语
# --------------------------------------------------------------------------- #
def quantize_int(t: torch.Tensor, bits: int, dim: int | None = -1) -> torch.Tensor:
    """对称量化。dim=None 表示 per-tensor（整块一个 scale）。"""
    if bits >= 32:
        return t
    qmax = float(2 ** (bits - 1) - 1)
    if dim is None:
        amax = t.abs().amax().clamp_min(1e-12)
        scale = amax / qmax
        return (torch.round(t / scale).clamp(-qmax, qmax)) * scale
    amax = t.abs().amax(dim=dim, keepdim=True).clamp_min(1e-12)
    scale = amax / qmax
    return (torch.round(t / scale).clamp(-qmax, qmax)) * scale


def quantize_mantissa(t: torch.Tensor, man_bits: int) -> torch.Tensor:
    """按尾数位宽 round-to-nearest（保留指数范围，不引入溢出）。"""
    if man_bits >= 23:
        return t
    ax = t.abs().clamp_min(1e-30)
    exponent = torch.floor(torch.log2(ax))
    step = torch.pow(2.0, exponent - man_bits)
    return torch.round(t / step) * step


def relative_error(orig: torch.Tensor, quant: torch.Tensor) -> float:
    denom = orig.norm().clamp_min(1e-12)
    return float(((quant - orig).norm() / denom).item())


def error_coherence(orig: torch.Tensor, quant: torch.Tensor) -> float:
    """跨位置（token）误差的系统性。

    1.0 = 所有 token 的误差方向完全一致（纯系统性偏置，softmax 无法抵消）；
    0.0 = 各位置误差方向随机（会被平均掉）。
    """
    e = (quant - orig).to(torch.float32)
    if e.dim() < 2:
        return 0.0
    flat = e.reshape(-1, e.shape[-1])  # (tokens, dim)
    if flat.shape[0] < 2:
        return 0.0
    mean_vec = flat.mean(0).norm().item()
    mean_norm = flat.norm(dim=-1).mean().item()
    return float(mean_vec / mean_norm) if mean_norm > 0 else 0.0


# --------------------------------------------------------------------------- #
# 配方
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class KvQuant:
    bits: int
    granularity: str = "per_token"          # per_token | per_channel | per_tensor
    targets: tuple[str, ...] = ("k_proj", "v_proj")  # 可只量化 K 或只量化 V
    layers: tuple[int, ...] | None = None   # None = 全部层
    heads: tuple[int, ...] | None = None    # None = 全部头


@dataclass(frozen=True)
class QuantRecipe:
    """一次"加速算子创伤"的完整描述。"""

    name: str = "fp32"
    weight_bits: int | None = None
    weight_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    act_man_bits: int | None = None
    act_targets: tuple[str, ...] = ("q_proj", "k_proj")
    # 真实 INT8 动态量化对激活做的是 per-tensor int8（不是尾数截断）；
    # 填 act_int_bits 才能和 torch.ao.quantization.quantize_dynamic 对齐
    act_int_bits: int | None = None
    act_int_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    kv: KvQuant | None = None
    # 兼容 v1 的写法：kv_bits 等价于 per_token 全层全头
    kv_bits: int | None = None

    @property
    def kv_quant(self) -> KvQuant | None:
        if self.kv is not None:
            return self.kv
        if self.kv_bits is not None:
            return KvQuant(bits=self.kv_bits, granularity="per_token")
        return None

    @property
    def is_noop(self) -> bool:
        return (
            self.weight_bits is None
            and self.act_man_bits is None
            and self.act_int_bits is None
            and self.kv_quant is None
        )


def _granularity_dim(granularity: str) -> int | None:
    if granularity == "per_token":
        return -1
    if granularity == "per_channel":
        return 1
    if granularity == "per_tensor":
        return None
    raise ValueError(f"未知粒度 {granularity!r}")


# 常用配方（v1 兼容 + v2 机制实验）
RECIPES: dict[str, QuantRecipe] = {
    "fp32": QuantRecipe("fp32"),
    "fp16": QuantRecipe("fp16", act_man_bits=10),
    "bf16": QuantRecipe("bf16", act_man_bits=7),
    "fp8_e4m3": QuantRecipe("fp8_e4m3", act_man_bits=3),
    "fp8_e5m2": QuantRecipe("fp8_e5m2", act_man_bits=2),
    # 与 torch.ao.quantization.quantize_dynamic(int8) 对齐的 fake 版本：权重 per-channel int8 + 激活 per-tensor int8
    "fake_int8_dynamic": QuantRecipe(
        "fake_int8_dynamic",
        weight_bits=8,
        weight_targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"),
        act_int_bits=8,
    ),
    "kv_int8": QuantRecipe("kv_int8", kv_bits=8),
    "kv_int4": QuantRecipe("kv_int4", kv_bits=4),
    "w_int8": QuantRecipe("w_int8", weight_bits=8),
    "w_int4": QuantRecipe("w_int4", weight_bits=4),
    "qk_int4": QuantRecipe("qk_int4", weight_bits=4, weight_targets=("q_proj", "k_proj")),
    "vo_int4": QuantRecipe("vo_int4", weight_bits=4, weight_targets=("v_proj", "o_proj")),
    "fp8_kv_int8": QuantRecipe("fp8_kv_int8", act_man_bits=3, kv_bits=8),
    "w4a4": QuantRecipe("w4a4", weight_bits=4, act_man_bits=3),
    # v2 机制配方
    "k_int4": QuantRecipe("k_int4", kv=KvQuant(4, "per_token", ("k_proj",))),
    "v_int4": QuantRecipe("v_int4", kv=KvQuant(4, "per_token", ("v_proj",))),
    "kv_int4_pertensor": QuantRecipe("kv_int4_pertensor", kv=KvQuant(4, "per_tensor")),
    "kv_int4_perchannel": QuantRecipe("kv_int4_perchannel", kv=KvQuant(4, "per_channel")),
    "kv_int4_pertoken": QuantRecipe("kv_int4_pertoken", kv=KvQuant(4, "per_token")),
    "kv_int8_pertoken": QuantRecipe("kv_int8_pertoken", kv=KvQuant(8, "per_token")),
    "kv_int8_pertensor": QuantRecipe("kv_int8_pertensor", kv=KvQuant(8, "per_tensor")),
    "kv_int8_perchannel": QuantRecipe("kv_int8_perchannel", kv=KvQuant(8, "per_channel")),
}


def _named_linears(model: torch.nn.Module, suffixes: Sequence[str]) -> list[tuple[str, torch.nn.Linear]]:
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and any(name.endswith(s) for s in suffixes):
            out.append((name, mod))
    return out


def _layer_index(module_name: str) -> int | None:
    m = LAYER_RE.search(module_name)
    return int(m.group(1)) if m else None


def _kv_transform(
    output: torch.Tensor, q: KvQuant, heads: Sequence[int] | None, n_heads: int | None = None
) -> torch.Tensor:
    """对 (B, L, H*dh) 的 K/V 做量化；支持只量化部分头。"""
    dim = _granularity_dim(q.granularity)
    if heads is None:
        return quantize_int(output, q.bits, dim=dim)

    B, L, D = output.shape
    if n_heads is None or n_heads <= 0 or D % n_heads != 0:
        return quantize_int(output, q.bits, dim=dim)
    dh = D // n_heads
    view = output.reshape(B, L, n_heads, dh)
    out = view.clone()
    for h in heads:
        if 0 <= h < n_heads:
            sub = view[:, :, h, :]
            if q.granularity == "per_token":
                qsub = quantize_int(sub, q.bits, dim=-1)
            elif q.granularity == "per_channel":
                qsub = quantize_int(sub, q.bits, dim=1)
            else:
                qsub = quantize_int(sub, q.bits, dim=None)
            out[:, :, h, :] = qsub
    return out.reshape(B, L, D)


@contextmanager
def apply_quant(model: torch.nn.Module, recipe: QuantRecipe) -> Iterator[dict[str, float]]:
    """在 with 块内让模型"降精度"，退出时逐位还原。"""
    stats: dict[str, float] = {
        "weight_rel_err": 0.0,
        "act_rel_err": 0.0,
        "kv_rel_err": 0.0,
        "w_qk_rel_err": 0.0,
        "w_vo_rel_err": 0.0,
        "kv_coherence": 0.0,
        "kv_err_norm": 0.0,
    }
    backups: list[tuple[torch.nn.Linear, torch.Tensor]] = []
    handles = []
    act_errs: list[float] = []
    kv_errs: list[float] = []
    coherences: list[float] = []

    q = recipe.kv_quant
    n_kv_heads = getattr(getattr(model, "config", None), "num_key_value_heads", None)
    n_kv_heads = int(n_kv_heads) if n_kv_heads else None

    try:
        if recipe.weight_bits is not None:
            targets = _named_linears(model, recipe.weight_targets)
            errs, qk_errs, vo_errs = [], [], []
            for mod_name, mod in targets:
                orig = mod.weight.detach().clone()
                backups.append((mod, orig))
                qw = quantize_int(orig.float(), recipe.weight_bits, dim=1).to(orig.dtype)
                err = relative_error(orig.float(), qw.float())
                errs.append(err)
                if mod_name.endswith(("q_proj", "k_proj")):
                    qk_errs.append(err)
                elif mod_name.endswith(("v_proj", "o_proj")):
                    vo_errs.append(err)
                with torch.no_grad():
                    mod.weight.copy_(qw)
            stats["weight_rel_err"] = sum(errs) / max(1, len(errs))
            stats["w_qk_rel_err"] = sum(qk_errs) / len(qk_errs) if qk_errs else 0.0
            stats["w_vo_rel_err"] = sum(vo_errs) / len(vo_errs) if vo_errs else 0.0

        if recipe.act_int_bits is not None:
            bits = int(recipe.act_int_bits)

            def int_hook(mod, args, output):
                if not isinstance(output, torch.Tensor):
                    return None
                qq = quantize_int(output, bits, dim=None)
                act_errs.append(relative_error(output, qq))
                return qq

            for _, mod in _named_linears(model, recipe.act_int_targets):
                handles.append(mod.register_forward_hook(int_hook))

        if recipe.act_man_bits is not None:
            man_bits = int(recipe.act_man_bits)

            def hook(mod, args, output):
                if not isinstance(output, torch.Tensor):
                    return None
                qq = quantize_mantissa(output, man_bits)
                act_errs.append(relative_error(output, qq))
                return qq

            for _, mod in _named_linears(model, recipe.act_targets):
                handles.append(mod.register_forward_hook(hook))

        if q is not None:
            def kv_hook(mod, args, output):
                if not isinstance(output, torch.Tensor):
                    return None
                qq = _kv_transform(output, q, q.heads, n_kv_heads)
                kv_errs.append(relative_error(output, qq))
                coherences.append(error_coherence(output, qq))
                return qq

            for suffix in q.targets:
                for name, mod in _named_linears(model, (suffix,)):
                    if q.layers is not None:
                        li = _layer_index(name)
                        if li is None or li not in q.layers:
                            continue
                    handles.append(mod.register_forward_hook(kv_hook))

        yield stats
    finally:
        for mod, orig in backups:
            with torch.no_grad():
                mod.weight.copy_(orig)
        for h in handles:
            h.remove()
        if act_errs:
            stats["act_rel_err"] = sum(act_errs) / len(act_errs)
        if kv_errs:
            stats["kv_rel_err"] = sum(kv_errs) / len(kv_errs)
            stats["kv_err_norm"] = stats["kv_rel_err"]
        if coherences:
            stats["kv_coherence"] = sum(coherences) / len(coherences)


def recipe_by_name(name: str) -> QuantRecipe:
    if name not in RECIPES:
        raise KeyError(f"未知配方 {name!r}，可用：{sorted(RECIPES)}")
    return RECIPES[name]

