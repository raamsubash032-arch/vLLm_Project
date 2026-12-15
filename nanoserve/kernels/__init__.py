"""Custom GPU kernels (Triton). Optional: everything has a PyTorch fallback.

Triton compiles Python-like kernels to NVIDIA (and AMD) GPU code. It doesn't
run on macOS, so on a Mac these stay disabled and the model uses plain PyTorch.

    from nanoserve import kernels
    kernels.enable_triton(True)   # only takes effect for CUDA tensors with Triton installed
"""

from __future__ import annotations

try:
    import triton  # noqa: F401

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

_enabled = False


def enable_triton(on: bool = True) -> None:
    global _enabled
    if on and not HAS_TRITON:
        raise RuntimeError("Triton is not installed (it needs Linux with an NVIDIA or AMD GPU)")
    _enabled = on


def use_triton_for(t) -> bool:
    return _enabled and t.is_cuda
