"""Weight-only quantization: INT8 per output channel, INT4 per group of input columns.

At batch size 1, decoding streams every weight from memory once per token, so
weights in fewer bits mean less memory and, given a kernel that reads them
directly, proportionally less time per token. Activations stay in bf16/fp16.

Both are round-to-nearest:

* INT8: symmetric, one scale per output row. q = round(w / scale), scale =
  max|w| / 127. 1 byte per weight.
* INT4: one (scale, zero point) per `group_size` consecutive input columns of a
  row, codes 0..15 packed two per byte. Asymmetric by default: the 16 levels
  span [min, max] of the group, w ~ (q - zero) * scale. Symmetric (zero fixed at
  8, levels spanning +-max|w|) wastes levels when a group's weights are lopsided;
  on Qwen2.5-0.5B that cost noticeably more perplexity (see the eval).
  Smaller groups track the weights more closely and cost more scales.

Speed depends entirely on the kernel. INT8 uses PyTorch's fused weight-only
kernel (`torch._weight_int8pack_mm`, on CPU and Apple MPS) when it exists,
which reads int8 weights directly: at batch size 1 that is faster than bf16,
because decoding is bound by memory traffic. Otherwise, and always for INT4,
`QuantLinear` dequantizes the whole weight before the matmul: correct and
portable, saves the memory, but slower than bf16. A fused INT4 kernel (Triton
on NVIDIA) is what makes INT4 fast. GPTQ (nanoserve/gptq.py) picks the INT4
codes to minimize each layer's output error on calibration data instead of
rounding each weight; it produces the same storage format
(`QuantLinear.from_int4_codes`).

The embedding and lm_head are left in full precision: they are lookup / output
layers where errors hurt most, and in tied models they share one matrix.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """w [out, in] -> (q int8 [out, in], scale [out, 1])."""
    scale = (w.abs().amax(dim=1, keepdim=True).float() / 127).clamp_min(1e-8)
    q = torch.round(w.float() / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


def quantize_int4(w: torch.Tensor, group_size: int = 128, symmetric: bool = False):
    """w [out, in] -> (packed uint8 [out, in/2], scale [out, G], zero [out, G]) with G = in/group_size."""
    out_f, in_f = w.shape
    if in_f % group_size or group_size % 2:
        raise ValueError(f"in_features {in_f} must be a multiple of an even group_size {group_size}")
    g = w.float().view(out_f, in_f // group_size, group_size)
    if symmetric:
        scale = (g.abs().amax(dim=-1, keepdim=True) / 7).clamp_min(1e-8)
        zero = torch.full_like(scale, 8.0)
    else:
        lo, hi = g.amin(dim=-1, keepdim=True), g.amax(dim=-1, keepdim=True)
        scale = ((hi - lo) / 15).clamp_min(1e-8)
        zero = torch.round(-lo / scale).clamp(0, 15)
    q = torch.round(g / scale + zero).clamp(0, 15).to(torch.uint8).view(out_f, in_f)
    return pack_int4(q), scale.squeeze(-1), zero.squeeze(-1)


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """uint8 codes in [0, 15], [out, in] -> uint8 [out, in/2]; column 2j in the low nibble."""
    return q[:, 0::2] | (q[:, 1::2] << 4)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [out, in/2] -> uint8 codes [out, in] in [0, 15]."""
    return torch.stack([packed & 0xF, packed >> 4], dim=-1).view(packed.shape[0], -1)


class QuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, bits: int, group_size: int = 128, symmetric: bool = False):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.bits, self.group_size = bits, group_size
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.dtype = linear.weight.dtype
        w = linear.weight.data
        if bits == 8:
            q, scale = quantize_int8(w)
        else:
            q, scale, zero = quantize_int4(w, group_size, symmetric)
            self.register_buffer("zero", zero.to(self.dtype))
        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale.to(self.dtype))
        self._fused: bool | None = None  # INT8 only: does torch._weight_int8pack_mm work here? (tried once)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.data.clone(), requires_grad=False)

    @classmethod
    def from_int4_codes(cls, linear: nn.Linear, codes: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor,
                        group_size: int) -> "QuantLinear":
        """Build an INT4 layer from codes chosen elsewhere (e.g. by GPTQ) instead of round-to-nearest.

        codes: uint8 [out, in] in 0..15; scale, zero: [out, in / group_size]. Same storage format
        as quantize_int4, so dequantize/forward/fake_quantize work unchanged.
        """
        self = cls.__new__(cls)
        nn.Module.__init__(self)
        self.bits, self.group_size = 4, group_size
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.dtype = linear.weight.dtype
        dev = linear.weight.device
        self.register_buffer("qweight", pack_int4(codes.to(device=dev, dtype=torch.uint8)))
        self.register_buffer("scale", scale.to(device=dev, dtype=self.dtype))
        self.register_buffer("zero", zero.to(device=dev, dtype=self.dtype))
        self._fused = None
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.data.clone(), requires_grad=False)
        return self

    def dequantize(self) -> torch.Tensor:
        if self.bits == 8:
            return self.qweight.to(self.dtype) * self.scale
        q = unpack_int4(self.qweight).to(self.dtype).view(self.out_features, -1, self.group_size)
        w = (q - self.zero.unsqueeze(-1)) * self.scale.unsqueeze(-1)
        return w.view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bits == 8 and self._fused is not False:
            try:
                y = torch._weight_int8pack_mm(x.reshape(-1, self.in_features), self.qweight,
                                              self.scale.view(-1).to(x.dtype))
                self._fused = True
                y = y.view(*x.shape[:-1], self.out_features)
                return y if self.bias is None else y + self.bias
            except (RuntimeError, NotImplementedError, AttributeError):
                if self._fused:  # it worked before: this is a real error
                    raise
                self._fused = False
        return F.linear(x, self.dequantize().to(x.dtype), self.bias)

    def extra_repr(self) -> str:
        g = f", group_size={self.group_size}" if self.bits == 4 else ""
        return f"{self.in_features} -> {self.out_features}, int{self.bits}{g}"


def quantize_model(model: nn.Module, bits: int, group_size: int = 128, symmetric: bool = False) -> nn.Module:
    """Replace every nn.Linear inside the decoder layers with a QuantLinear, in place."""
    for layer in model.layers:
        for parent in (layer.attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, QuantLinear(child, bits, group_size, symmetric))
    return model


def model_bytes(model: nn.Module) -> dict:
    """Bytes of weights, split into quantized decoder layers and the rest (shared tensors counted once)."""
    seen, total, quant = set(), 0, 0
    for mod_name, mod in model.named_modules():
        for t in list(mod.parameters(recurse=False)) + list(mod.buffers(recurse=False)):
            if t.data_ptr() in seen or mod_name == "rope":
                continue
            seen.add(t.data_ptr())
            n = t.numel() * t.element_size()
            total += n
            if isinstance(mod, QuantLinear) or mod_name.startswith("layers."):
                quant += n
    return {"total": total, "decoder_layers": quant, "embedding_and_norms": total - quant}


def fake_quantize(model: nn.Module) -> nn.Module:
    """Replace every QuantLinear with a plain nn.Linear holding its dequantized weight, in place.

    Same numbers as QuantLinear's dequantize-then-matmul path (the rounding is
    baked into the weight), but at full bf16 speed and memory. Used for accuracy
    evals, where speed of the quantized kernel is beside the point.
    """
    for layer in model.layers:
        for parent in (layer.attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, QuantLinear):
                    lin = nn.Linear(child.in_features, child.out_features, bias=child.bias is not None,
                                    device=child.qweight.device, dtype=child.dtype)
                    lin.weight.data = child.dequantize()
                    if child.bias is not None:
                        lin.bias.data = child.bias.data
                    setattr(parent, name, lin)
    return model
