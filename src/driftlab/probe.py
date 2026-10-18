"""注意力探针：在不保存 (L×L) 全矩阵的前提下，逐层抽取注意力统计量。

为什么需要它
------------
"上下文淹没" 与 "注意力熵爆炸" 是两个机制假设，只测输出 logits 无法区分
「模型没看见指令」和「模型看见了但不敢说」。探针在每层 self_attn 的 forward hook
里把注意力矩阵**立即降解**为 (熵, 最大质量, 各片段质量)，然后把权重置空释放内存——
24 层 × 14 头 × 1024² 的 fp32 全矩阵要 ~1.4GB，降解后只剩几百个 float。
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .metrics import attention_summary


class AttentionProbe:
    """逐层注意力统计。用法::

        probe = AttentionProbe(model)
        with probe:
            probe.spans = {"instruction": [(10, 40)], "rag": [(40, 400)]}
            model(input_ids, output_attentions=True)
        stats = probe.take()
    """

    def __init__(
        self,
        model: torch.nn.Module,
        spans: Mapping[str, Sequence[tuple[int, int]]] | None = None,
        layers: Sequence[int] | None = None,
        enabled: bool = True,
    ) -> None:
        self.model = model
        self.spans: dict[str, Sequence[tuple[int, int]]] = dict(spans or {})
        self.enabled = enabled
        base = getattr(model, "model", model)
        blocks = base.layers
        self.n_layers = len(blocks)
        self.layer_ids = (
            list(range(self.n_layers)) if layers is None else [int(i) for i in layers]
        )
        self._handles: list[Any] = []
        self._store: list[dict[str, np.ndarray]] | None = None
        self._block_layers = blocks

    # ---- 生命周期 ----
    def attach(self) -> "AttentionProbe":
        if self._handles:
            return self
        for idx in self.layer_ids:
            attn_mod = self._block_layers[idx].self_attn
            self._handles.append(
                attn_mod.register_forward_hook(self._make_hook(idx))
            )
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "AttentionProbe":
        return self.attach()

    def __exit__(self, *exc: Any) -> None:
        self.detach()

    # ---- hook ----
    def _make_hook(self, idx: int):
        def hook(module, args, output):
            if not self.enabled:
                return None
            weights = self._find_weights(output)
            if weights is not None and weights.dim() >= 3:
                summary = attention_summary(weights, self.spans)
                if self._store is not None:
                    self._store[idx] = summary
            return self._strip(output)

        return hook

    @staticmethod
    def _find_weights(output: Any) -> torch.Tensor | None:
        if isinstance(output, torch.Tensor):
            return output if output.dim() == 4 else None
        if isinstance(output, (tuple, list)):
            best = None
            for item in output:
                if isinstance(item, torch.Tensor) and item.dim() == 4:
                    best = item
            return best
        return None

    @staticmethod
    def _strip(output: Any) -> Any:
        if not isinstance(output, (tuple, list)):
            return output
        new = []
        for item in output:
            if isinstance(item, torch.Tensor) and item.dim() == 4:
                new.append(None)
            else:
                new.append(item)
        return tuple(new)

    # ---- 读取 ----
    def reset(self) -> None:
        self._store = {}

    def take(self) -> dict[str, Any]:
        """返回本次前向的逐层统计。

        Returns:
            layer_entropy:  (n_probed, H)
            layer_max_mass:(n_probed, H)
            spans:          {name: (n_probed, H)}
            layers:         被探测的层号
        """
        if self._store is None:
            raise RuntimeError("probe 未在记录状态：请先 reset() 并跑一次前向")
        ent, mm, span_acc = [], [], {}
        last_ent, last_mm, rows = [], [], []
        for idx in self.layer_ids:
            s = self._store.get(idx)
            if s is None:  # 该层没被走到（通常是提前中断）
                continue
            ent.append(np.asarray(s["entropy"]))
            mm.append(np.asarray(s["max_mass"]))
            last_ent.append(np.asarray(s.get("entropy_last", np.zeros_like(s["entropy"]))))
            last_mm.append(np.asarray(s.get("max_mass_last", np.zeros_like(s["max_mass"]))))
            if "last_row" in s:
                rows.append(np.asarray(s["last_row"]))
            for k, v in s.items():
                if k.startswith("span:"):
                    span_acc.setdefault(k[5:], []).append(np.asarray(v))
        return {
            "layers": [l for l, _ in
                       zip(self.layer_ids, [self._store.get(i) for i in self.layer_ids])
                       if _ is not None],
            "layer_entropy": np.stack(ent) if ent else np.zeros((0, 1)),
            "layer_entropy_last": np.stack(last_ent) if last_ent else np.zeros((0, 1)),
            "layer_max_mass": np.stack(mm) if mm else np.zeros((0, 1)),
            "layer_max_mass_last": np.stack(last_mm) if last_mm else np.zeros((0, 1)),
            "spans": {k: np.stack(v) for k, v in span_acc.items()},
            "last_rows": np.stack(rows) if rows else None,
        }


def probe_forward(
    bundle,
    input_ids: torch.Tensor,
    spans: Mapping[str, Sequence[tuple[int, int]]] | None = None,
    layers: Sequence[int] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """一次前向，同时拿走 next-token logits 与注意力统计。"""
    probe = AttentionProbe(bundle.model, layers=layers)
    with probe:
        probe.reset()
        probe.spans = dict(spans or {})
        with torch.inference_mode():
            out = bundle.model(
                input_ids=input_ids,
                use_cache=False,
                output_attentions=True,
            )
        stats = probe.take()
    return out.logits[0, -1].float(), stats


def aggregate_stats(stats: dict[str, Any], layer_slice: slice | None = None) -> dict[str, float]:
    """把逐层统计压成可直接进 CSV 的标量。"""
    ent = stats["layer_entropy"]
    mm = stats["layer_max_mass"]
    ent_last = stats.get("layer_entropy_last", ent)
    mm_last = stats.get("layer_max_mass_last", mm)
    if layer_slice is not None:
        ent = ent[layer_slice]
        mm = mm[layer_slice]
        ent_last = ent_last[layer_slice]
        mm_last = mm_last[layer_slice]
    out = {
        "entropy_mean": float(ent.mean()) if ent.size else float("nan"),
        "entropy_layer_last": float(ent[-1].mean()) if ent.size else float("nan"),
        "entropy_layer_max": float(ent.mean(-1).max()) if ent.size else float("nan"),
        # 生成位置（最后一个 query）的熵：与 next-token 分布最相关的解释变量
        "query_entropy": float(ent_last.mean()) if ent_last.size else float("nan"),
        "max_mass_mean": float(mm.mean()) if mm.size else float("nan"),
        "query_max_mass": float(mm_last.mean()) if mm_last.size else float("nan"),
    }
    for name, arr in stats["spans"].items():
        if layer_slice is not None:
            arr = arr[layer_slice]
        out[f"mass_{name}"] = float(arr.mean()) if arr.size else float("nan")
    return out
