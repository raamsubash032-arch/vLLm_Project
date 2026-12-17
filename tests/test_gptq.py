import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from nanoserve.gptq import gptq_quantize_model, gptq_quantize_weight, output_error  # noqa: E402
from nanoserve.model import Transformer  # noqa: E402
from nanoserve.quantize import QuantLinear, quantize_int4, quantize_model, unpack_int4  # noqa: E402
from test_model import TINY  # noqa: E402


def correlated_inputs(n, d, seed=0):
    """Activations like a real model's: correlated features, a few with much larger scale."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(d, d, generator=g) / d ** 0.5
    scale = torch.ones(d)
    scale[torch.randperm(d, generator=g)[: d // 16]] = 10.0  # outlier channels
    return (torch.randn(n, d, generator=g) @ mix + 0.1 * torch.randn(n, d, generator=g)) * scale


def deq(codes, scale, zero, g):
    out, cols = codes.shape
    return ((codes.float().view(out, -1, g) - zero.unsqueeze(-1)) * scale.unsqueeze(-1)).view(out, cols)


@pytest.mark.parametrize("symmetric", [False, True])
def test_identity_hessian_reduces_to_round_to_nearest(symmetric):
    # With H = I there is no correlation to exploit: no error is propagated, so GPTQ = RTN exactly.
    torch.manual_seed(0)
    W = torch.randn(48, 256)
    codes, scale, zero = gptq_quantize_weight(W, torch.eye(256), group_size=64, symmetric=symmetric,
                                              percdamp=0.0)
    packed, s_ref, z_ref = quantize_int4(W, 64, symmetric)
    assert torch.equal(codes, unpack_int4(packed))
    torch.testing.assert_close(scale, s_ref)
    torch.testing.assert_close(zero, z_ref)


@pytest.mark.parametrize("act_order", [False, True])
@pytest.mark.parametrize("group_size", [32, 128])
def test_gptq_beats_round_to_nearest_on_output_error(group_size, act_order):
    torch.manual_seed(0)
    W = torch.randn(96, 256)
    X = correlated_inputs(2048, 256)
    H = X.T @ X
    codes, scale, zero = gptq_quantize_weight(W, H, group_size=group_size, act_order=act_order)
    assert codes.dtype == torch.uint8 and int(codes.max()) <= 15
    packed, s_ref, z_ref = quantize_int4(W, group_size)
    err_gptq = output_error(W, deq(codes, scale, zero, group_size), H)
    err_rtn = output_error(W, deq(unpack_int4(packed), s_ref, z_ref, group_size), H)
    assert err_gptq < 0.7 * err_rtn, (err_gptq, err_rtn)


def test_from_int4_codes_round_trips_through_quantlinear():
    torch.manual_seed(0)
    lin = nn.Linear(128, 32, bias=True)
    codes = torch.randint(0, 16, (32, 128), dtype=torch.uint8)
    scale, zero = torch.rand(32, 4) + 0.01, torch.randint(0, 16, (32, 4)).float()
    q = QuantLinear.from_int4_codes(lin, codes, scale, zero, 32)
    torch.testing.assert_close(q.dequantize(), deq(codes, scale, zero, 32))
    x = torch.randn(3, 128)
    torch.testing.assert_close(q(x), x @ deq(codes, scale, zero, 32).T + lin.bias)


def test_whole_model_gptq_is_closer_to_full_precision_than_rtn():
    cfg = copy.deepcopy(TINY)
    torch.manual_seed(0)
    model = Transformer(cfg).eval()
    for p in model.parameters():  # default init is too uniform to show a difference
        p.data.normal_(0, 0.2)
    calib = torch.randint(0, cfg.vocab_size, (16, 32))
    held_out = torch.randint(0, cfg.vocab_size, (8, 32))
    with torch.no_grad():
        ref = model(held_out)
        rtn = quantize_model(copy.deepcopy(model), 4, group_size=32)(held_out)
        gq_model = gptq_quantize_model(copy.deepcopy(model), calib, group_size=32, batch_size=4)
        gq = gq_model(held_out)
    n_quant = sum(isinstance(m, QuantLinear) for m in gq_model.modules())
    assert n_quant == cfg.num_layers * 7
    err_rtn, err_gptq = (rtn - ref).pow(2).mean().item(), (gq - ref).pow(2).mean().item()
    assert err_gptq < err_rtn, (err_gptq, err_rtn)


@pytest.mark.parametrize("act_order", [False, True])
def test_stacking_modules_that_share_an_input_changes_nothing(act_order):
    # gptq_quantize_model quantizes q/k/v (and gate/up) as one stacked matrix: rows are independent.
    torch.manual_seed(0)
    A, B = torch.randn(40, 128), torch.randn(24, 128)
    X = correlated_inputs(1024, 128)
    H = X.T @ X
    ca, sa, za = gptq_quantize_weight(A, H, 32, act_order=act_order)
    cb, sb, zb = gptq_quantize_weight(B, H, 32, act_order=act_order)
    c, s, z = gptq_quantize_weight(torch.cat([A, B]), H, 32, act_order=act_order)
    assert torch.equal(c, torch.cat([ca, cb]))
    torch.testing.assert_close(s, torch.cat([sa, sb]))
    torch.testing.assert_close(z, torch.cat([za, zb]))
