"""Phase 5 tests: the fused Triton add+RMSNorm kernel. Needs an NVIDIA GPU with Triton.

The reference-vs-reference parts run everywhere; the kernel tests skip without CUDA + Triton.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanoserve import kernels  # noqa: E402
from nanoserve.kernels.rmsnorm import add_rmsnorm_reference  # noqa: E402
from nanoserve.model import RMSNorm  # noqa: E402

gpu = pytest.mark.skipif(not (torch.cuda.is_available() and kernels.HAS_TRITON), reason="needs CUDA + Triton")


def test_reference_matches_model_rmsnorm():
    """The kernel is checked against add_rmsnorm_reference, so that must equal the model's own path."""
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        norm = RMSNorm(96, 1e-6).to(dtype)
        norm.weight.data = torch.randn(96).to(dtype)
        x, h = torch.randn(5, 96).to(dtype), torch.randn(5, 96).to(dtype)
        y, s = add_rmsnorm_reference(h, x, norm.weight, norm.eps)
        assert torch.equal(s, x + h)
        assert torch.equal(y, norm(x + h))
        y0, _ = add_rmsnorm_reference(x, None, norm.weight, norm.eps)
        assert torch.equal(y0, norm(x))


@gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(1, 896), (7, 1536), (3, 5, 2048), (512, 4096), (2, 1000)])
@pytest.mark.parametrize("with_residual", [True, False])
def test_kernel_matches_reference(dtype, shape, with_residual):
    from nanoserve.kernels.rmsnorm import add_rmsnorm_triton

    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    r = torch.randn(shape, device="cuda", dtype=dtype) if with_residual else None
    w = torch.randn(shape[-1], device="cuda", dtype=dtype)
    y_ref, s_ref = add_rmsnorm_reference(x, r, w, 1e-6)
    y, s = add_rmsnorm_triton(x, r, w, 1e-6)
    assert torch.equal(s, s_ref)  # the residual sum is a plain add: must be bit-exact
    # Reduction order differs (tree vs PyTorch's), so allow ~1 unit in the last place.
    tol = {torch.float32: 1e-5, torch.bfloat16: 1.6e-2, torch.float16: 2e-3}[dtype]
    torch.testing.assert_close(y, y_ref, atol=tol, rtol=tol)


@gpu
def test_model_with_triton_matches_without():
    from test_model import TINY
    from nanoserve.model import Transformer

    torch.manual_seed(0)
    model = Transformer(TINY).cuda().eval()
    ids = torch.randint(0, TINY.vocab_size, (2, 16), device="cuda")
    with torch.no_grad():
        kernels.enable_triton(False)
        ref = model(ids)
        kernels.enable_triton(True)
        try:
            out = model(ids)
        finally:
            kernels.enable_triton(False)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
    assert torch.equal(out.argmax(-1), ref.argmax(-1))
