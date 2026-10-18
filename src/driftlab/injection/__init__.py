"""四类诱发变量（x_1..x_4）的干预实现。

- `quant`    : 数值精度创伤（因素 3/4/9）→ 注意力分数误差
- `context`  : 信息过载创伤（因素 5/6）→ 上下文淹没
- `pressure` : 用户压力创伤（因素 1/2/7）→ 重复追问 / 重复惩罚
- `conflict` : 冲突指令创伤（因素 8）→ 分布多峰
"""

from .context import ContextRecipe, prompt_with_spans
from .conflict import ConflictRecipe, build_conflict_prompt
from .pressure import apply_repetition_penalty, build_repeat_dialogue, penalty_sweep
from .quant import RECIPES, QuantRecipe, apply_quant, quantize_int, quantize_mantissa

__all__ = [
    "ContextRecipe",
    "prompt_with_spans",
    "ConflictRecipe",
    "build_conflict_prompt",
    "apply_repetition_penalty",
    "build_repeat_dialogue",
    "penalty_sweep",
    "RECIPES",
    "QuantRecipe",
    "apply_quant",
    "quantize_int",
    "quantize_mantissa",
]
