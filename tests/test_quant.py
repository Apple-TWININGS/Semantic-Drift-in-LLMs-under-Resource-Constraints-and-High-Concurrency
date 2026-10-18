"""量化原语与"可逆性"测试：fake-quant 必须能逐位还原权重。"""

from __future__ import annotations

import torch

from driftlab.injection.quant import (
    QuantRecipe,
    apply_quant,
    quantize_int,
    quantize_mantissa,
    relative_error,
)


def test_quantize_int_error_bound():
    torch.manual_seed(0)
    t = torch.randn(64, 128)
    for bits in (8, 4):
        q = quantize_int(t, bits, dim=1)
        # 对称均匀量化的最大绝对误差 = absmax / (2^bits - 1)
        amax = t.abs().amax(dim=1, keepdim=True)
        qmax = 2 ** (bits - 1) - 1
        assert (q - t).abs().max() <= (amax / qmax).max().item() + 1e-6


def test_quantize_int_8bit_is_close_to_identity():
    torch.manual_seed(0)
    t = torch.randn(32, 64)
    q = quantize_int(t, 8, dim=1)
    assert relative_error(t, q) < 1e-2


def test_quantize_mantissa_roundtrip():
    torch.manual_seed(0)
    t = torch.randn(256)
    for man_bits in (10, 7, 3):
        q = quantize_mantissa(t, man_bits)
        r = relative_error(t, q)
        # bf16(7) 的相对误差应在 1e-3 量级，fp8(3) 在 1e-1 量级
        assert r < {10: 1e-3, 7: 1e-2, 3: 2e-1}[man_bits]


def test_quantize_mantissa_fp16_is_almost_lossless():
    torch.manual_seed(0)
    t = torch.randn(128)
    assert relative_error(t, quantize_mantissa(t, 10)) < 1e-3


def _tiny_model():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 8, bias=False)
            self.k_proj = torch.nn.Linear(8, 8, bias=False)
            self.other = torch.nn.Linear(8, 8, bias=False)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Block()

    torch.manual_seed(1)
    return M()


def test_apply_quant_restores_weights_exactly():
    model = _tiny_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    recipe = QuantRecipe("w_int4", weight_bits=4)
    with apply_quant(model, recipe) as stats:
        during = model.block.q_proj.weight.detach().clone()
        assert stats["weight_rel_err"] > 0
        assert not torch.allclose(during, before["block.q_proj.weight"])
        # 未被选中的层不应被改动
        assert torch.allclose(
            model.block.other.weight, before["block.other.weight"]
        )
    after = {k: v.clone() for k, v in model.state_dict().items()}
    for k in before:
        assert torch.equal(before[k], after[k]), f"{k} 没有被逐位还原"


def test_apply_quant_activation_hook_restores_on_exit():
    model = _tiny_model()
    x = torch.randn(4, 8)
    y0 = model.block.q_proj(x).detach().clone()
    recipe = QuantRecipe("fp8", act_man_bits=3, act_targets=("q_proj",))
    with apply_quant(model, recipe) as stats:
        y1 = model.block.q_proj(x)
        assert not torch.allclose(y0, y1)
    assert stats["act_rel_err"] > 0
    y2 = model.block.q_proj(x)
    assert torch.equal(y0, y2.detach())


def test_noop_recipe_does_nothing():
    model = _tiny_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with apply_quant(model, QuantRecipe("fp32")) as stats:
        pass
    assert stats["weight_rel_err"] == 0.0
    for k, v in model.state_dict().items():
        assert torch.equal(before[k], v)

