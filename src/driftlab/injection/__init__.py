"""四类诱发变量的干预实现。"""

from .context import ContextRecipe, prompt_with_spans
from .conflict import ConflictRecipe, build_conflict_prompt
from .interference import (
    DOC_TYPES,
    InterferenceRecipe,
    build_interference,
    distractor_dose,
    render_with_spans,
)
from .pressure import apply_repetition_penalty, build_repeat_dialogue, penalty_sweep
from .quant import (
    RECIPES,
    KvQuant,
    QuantRecipe,
    apply_quant,
    error_coherence,
    quantize_int,
    quantize_mantissa,
    recipe_by_name,
)

__all__ = [
    "ContextRecipe",
    "prompt_with_spans",
    "ConflictRecipe",
    "build_conflict_prompt",
    "DOC_TYPES",
    "InterferenceRecipe",
    "build_interference",
    "distractor_dose",
    "render_with_spans",
    "apply_repetition_penalty",
    "build_repeat_dialogue",
    "penalty_sweep",
    "RECIPES",
    "KvQuant",
    "QuantRecipe",
    "apply_quant",
    "error_coherence",
    "quantize_int",
    "quantize_mantissa",
    "recipe_by_name",
]
