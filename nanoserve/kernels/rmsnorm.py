"""Fused residual-add + RMSNorm, in Triton.

Every decoder layer does this twice:

    x = x + sublayer_output            # residual add
    y = rmsnorm(x) * weight            # normalize for the next sublayer

In eager PyTorch that is ~7 kernel launches (add; float cast; square; mean;
rsqrt; multiply; cast back and multiply by the weight) and several round trips
through GPU memory for a [tokens, hidden] tensor. This kernel does it in one
launch: each program loads one row of x and of the residual once, keeps
everything in registers, and writes back the new residual and the normalized
row. The work is pure memory traffic, so fewer passes = faster, and at batch
size 1 fewer launches = faster.

The rounding matches `nanoserve.model.RMSNorm` exactly: the sum is rounded to
the activation dtype (as eager `x + h` would be), statistics are computed in
float32, and the normalized row is rounded before the weight multiply.
`tests/test_triton.py` checks it against `add_rmsnorm_reference`.
"""

from __future__ import annotations

import torch

from nanoserve.kernels import HAS_TRITON


def add_rmsnorm_reference(x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, eps: float):
    """PyTorch version with identical semantics: returns (normed, new_residual)."""
    if residual is not None:
        x = x + residual
    dtype = x.dtype
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(dtype), x


if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _add_rmsnorm_kernel(
        X, R, W, Y, S,  # input, residual, weight, normed output, new residual output
        stride_x, stride_r, stride_y, stride_s,
        N, eps,
        HAS_RESIDUAL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0)
        if HAS_RESIDUAL:
            r = tl.load(R + row * stride_r + cols, mask=mask, other=0.0)
            x = x + r  # in the activation dtype, rounded exactly like eager PyTorch
            tl.store(S + row * stride_s + cols, x, mask=mask)
        xf = x.to(tl.float32)
        var = tl.sum(xf * xf, axis=0) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        normed = (xf * rstd).to(Y.dtype.element_ty)
        w = tl.load(W + cols, mask=mask, other=0.0)
        y = w.to(tl.float32) * normed.to(tl.float32)
        tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=mask)

    def add_rmsnorm_triton(x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, eps: float):
        shape = x.shape
        N = shape[-1]
        x2 = x.reshape(-1, N)
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        M = x2.shape[0]
        y = torch.empty_like(x2)
        if residual is not None:
            r2 = residual.reshape(-1, N).contiguous()
            s = torch.empty_like(x2)
        else:
            r2, s = x2, x2  # unused (HAS_RESIDUAL=False), but must be valid pointers
        BLOCK = triton.next_power_of_2(N)
        if BLOCK > 65536:
            raise ValueError(f"hidden size {N} too large for a single-block row kernel")
        num_warps = 4 if BLOCK <= 2048 else 8 if BLOCK <= 8192 else 16
        _add_rmsnorm_kernel[(M,)](
            x2, r2, weight, y, s,
            x2.stride(0), r2.stride(0), y.stride(0), s.stride(0),
            N, eps,
            HAS_RESIDUAL=residual is not None, BLOCK=BLOCK, num_warps=num_warps,
        )
        new_res = s.view(shape) if residual is not None else x
        return y.view(shape), new_res


def add_rmsnorm(x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, eps: float):
    """Fused kernel when enabled for this tensor, otherwise the PyTorch reference."""
    from nanoserve.kernels import use_triton_for

    if HAS_TRITON and use_triton_for(x):
        return add_rmsnorm_triton(x, residual, weight, eps)
    return add_rmsnorm_reference(x, residual, weight, eps)
