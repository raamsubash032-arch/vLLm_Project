"""Phase 5 tests: weight-only INT8 / INT4 quantization."""

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanoserve.model import Transformer  # noqa: E402
from nanoserve.quantize import (QuantLinear, model_bytes, pack_int4, quantize_int4, quantize_int8,  # noqa: E402
                                quantize_model, unpack_int4)
from test_model import TINY  # noqa: E402


def test_int4_pack_unpack_roundtrip():
    q = torch.randint(0, 16, (5, 64), dtype=torch.uint8)
    packed = pack_int4(q)
    assert packed.dtype == torch.uint8 and packed.shape == (5, 32)
    assert torch.equal(unpack_int4(packed), q)


def test_quantization_error_is_within_half_a_step():
    torch.manual_seed(0)
    w = torch.randn(32, 256)
    q8, s8 = quantize_int8(w)
    assert (q8.float() * s8 - w).abs().le(s8 / 2 + 1e-6).all()

    for symmetric in (True, False):
        p4, s4, z4 = quantize_int4(w, group_size=64, symmetric=symmetric)
        deq = (unpack_int4(p4).float().view(32, 4, 64) - z4.unsqueeze(-1)) * s4.unsqueeze(-1)
        assert (deq.view(32, 256) - w).abs().le(s4.repeat_interleave(64, 1) / 2 + 1e-5).all()


def test_asymmetric_int4_beats_symmetric_on_lopsided_weights():
    torch.manual_seed(0)
    w = torch.randn(64, 256) + 1.5  # every group's values sit mostly on one side of zero
    errs = {}
    for symmetric in (True, False):
        lin = nn.Linear(256, 64, bias=False)
        lin.weight.data = w.clone()
        errs[symmetric] = (QuantLinear(lin, 4, 64, symmetric).dequantize() - w).pow(2).mean()
    assert errs[False] < 0.5 * errs[True]


@pytest.mark.parametrize("bits,tol", [(8, 0.02), (4, 0.2)])
def test_quant_linear_close_to_linear(bits, tol):
    torch.manual_seed(0)
    lin = nn.Linear(256, 64, bias=True)
    x = torch.randn(3, 256)
    ql = QuantLinear(lin, bits, group_size=32)
    rel = (ql(x) - lin(x)).norm() / lin(x).norm()
    assert rel < tol, rel
    # The fused INT8 kernel (when present) and plain dequantize-then-matmul agree.
    torch.testing.assert_close(ql(x), torch.nn.functional.linear(x, ql.dequantize(), lin.bias),
                               atol=1e-4, rtol=1e-4)


def test_quantized_model_memory_and_outputs():
    torch.manual_seed(0)
    cfg = copy.deepcopy(TINY)
    cfg.intermediate_size = 128
    ref = Transformer(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        base = ref(ids)
    before = model_bytes(ref)
    for bits in (8, 4):
        m = quantize_model(copy.deepcopy(ref), bits, group_size=16)
        after = model_bytes(m)
        assert after["decoder_layers"] < before["decoder_layers"] * (0.6 if bits == 8 else 0.4)
        assert after["embedding_and_norms"] == before["embedding_and_norms"]
        with torch.no_grad():
            out = m(ids)
        # Quantized logits should still rank like the original's.
        corr = torch.corrcoef(torch.stack([out.flatten(), base.flatten()]))[0, 1]
        assert corr > (0.99 if bits == 8 else 0.9), (bits, corr)


def test_fake_quantize_matches_quantlinear_dequant_path():
    from nanoserve.quantize import fake_quantize

    torch.manual_seed(0)
    ref = Transformer(TINY).eval()
    q = quantize_model(copy.deepcopy(ref), 4, group_size=16)
    for layer in q.layers:  # force the dequantize-then-matmul path everywhere
        for mod in list(layer.attn.children()) + list(layer.mlp.children()):
            if isinstance(mod, QuantLinear):
                mod._fused = False
    fake = fake_quantize(copy.deepcopy(q))
    assert not any(isinstance(m, QuantLinear) for m in fake.modules())
    ids = torch.randint(0, TINY.vocab_size, (2, 9))
    with torch.no_grad():
        torch.testing.assert_close(fake(ids), q(ids))
