"""模型加载与确定性控制。

设计取舍
--------
- 默认 **CPU + float32 + eager attention**：唯一能在没有 GPU 的机器上稳定复现、
  又能拿到真实注意力矩阵的配置。
- `local_files_only=True`：实验只用本地缓存权重，避免"今天能跑明天不能跑"。
- 每次运行前固定种子/线程数，并记录 torch / transformers 版本进结果文件。
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from .config import ModelConfig

ModelSpec = ModelConfig  # 兼容别名：外部脚本习惯叫 ModelSpec

_DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
}


@dataclass
class ModelBundle:
    model: Any
    tokenizer: Any
    spec: ModelConfig
    dtype: torch.dtype
    info: dict[str, Any] = field(default_factory=dict)

    # ---- 便捷访问 ----
    @property
    def n_layers(self) -> int:
        return int(self.model.config.num_hidden_layers)

    @property
    def n_heads(self) -> int:
        return int(self.model.config.num_attention_heads)

    @property
    def n_kv_heads(self) -> int:
        return int(getattr(self.model.config, "num_key_value_heads", self.n_heads))

    @property
    def device(self) -> torch.device:
        return torch.device(self.spec.device)

    def encode(
        self,
        text: str,
        *,
        offsets: bool = False,
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        return self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=offsets,
        )

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)

    def chat_prefix(self, system: str | None = None) -> str:
        """返回 chat template 的"开头部分"字符串（不含用户内容）。

        用于手工拼装长上下文：`prefix + user_content + suffix`。
        """
        msgs: list[dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": "\u0000"})
        rendered = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        head, _, tail = rendered.partition("\u0000")
        return head, tail

    def next_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """返回最后一个位置上的 logits（float32, (V,)）。"""
        with torch.inference_mode():
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                **kwargs,
            )
        return out.logits[0, -1].float()

    def full_logits(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        with torch.inference_mode():
            out = self.model(input_ids=input_ids, use_cache=False, **kwargs)
        return out.logits[0].float()


def set_determinism(seed: int, threads: int | None = None) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)  # CPU eager 路径本身就是确定的
    if threads:
        torch.set_num_threads(int(threads))


def load_model(spec: ModelConfig = ModelConfig(), threads: int | None = None) -> ModelBundle:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers

    set_determinism(20260419, threads)
    tokenizer = AutoTokenizer.from_pretrained(
        spec.name, revision=spec.revision, local_files_only=spec.local_files_only
    )
    dtype = _DTYPE_MAP.get(spec.dtype, torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        spec.name,
        revision=spec.revision,
        dtype=dtype,
        attn_implementation=spec.attn_implementation,
        local_files_only=spec.local_files_only,
        low_cpu_mem_usage=True,
    )
    model.to(spec.device)
    model.eval()
    if model.generation_config is not None:
        model.generation_config.pad_token_id = tokenizer.eos_token_id
    info = {
        "name": spec.name,
        "dtype": str(dtype),
        "attn_implementation": spec.attn_implementation,
        "device": spec.device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "layers": model.config.num_hidden_layers,
        "heads": model.config.num_attention_heads,
        "kv_heads": getattr(model.config, "num_key_value_heads", None),
        "hidden": model.config.hidden_size,
    }
    return ModelBundle(model=model, tokenizer=tokenizer, spec=spec, dtype=dtype, info=info)
