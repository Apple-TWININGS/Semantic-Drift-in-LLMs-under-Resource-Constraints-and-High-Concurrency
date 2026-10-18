"""driftlab —— 大模型语义漂移（"赛博工伤"）的受控变量实验台。

设计原则
--------
1. **可复现**：所有实验固定随机种子、固定线程数、固定模型 revision，结果落盘为
   JSONL + CSV，图表由脚本从原始数据重绘。
2. **控制变量**：一次只动一个诱发变量（x_1..x_4），其余保持 reference 状态，
   漂移量以 reference 前向的下一词分布为基准计算（JSD / top-1 翻转 / 目标词 logit 位移）。
3. **机制可解释**：不只看输出，还看注意力——每层的注意力熵、对指令片段/噪声片段的
   注意力质量（attention mass），用来验证"上下文淹没"而非只报告最终指标。
"""

from .config import Config, load_config
from .metrics import (
    attention_entropy,
    jsd,
    kl,
    next_token_dist,
    target_logit_shift,
    top1,
)
from .models import ModelBundle, ModelSpec, load_model

__version__ = "0.1.0"

__all__ = [
    "Config",
    "load_config",
    "ModelBundle",
    "ModelSpec",
    "load_model",
    "jsd",
    "kl",
    "top1",
    "next_token_dist",
    "attention_entropy",
    "target_logit_shift",
    "__version__",
]
