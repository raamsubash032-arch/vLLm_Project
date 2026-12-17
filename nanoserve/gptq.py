"""GPTQ: INT4 weights chosen to minimize each layer's output error, not each weight's.

Round-to-nearest (quantize.py) rounds every weight independently. GPTQ
(Frantar et al., 2022) quantizes a layer's input columns one at a time and,
after rounding column j, adjusts the not-yet-quantized columns to cancel the
error that rounding caused in the layer's *output* on real activations:

    minimize  || W X - Q X ||^2     with X = calibration inputs to this layer

The second-order information is the Hessian H = 2 X Xᵀ (in_features²). With
the upper Cholesky factor U of H⁻¹, quantizing column j and propagating its
error is

    err      = (w_j - q_j) / U[j, j]
    W[:, k] -= err · U[j, k]        for every later column k

done in blocks of 128 columns so the big update is one matmul (the "lazy batch"
trick from the paper). The output is ordinary group-wise INT4 (codes 0..15,
one scale and zero point per group), the same format as round-to-nearest, so
the engine, kernels and evals need no changes.

Layers are calibrated in order, each on the outputs of the already-quantized
layers before it, and within a decoder layer in four stages (q/k/v share an
input, then o, then gate/up, then down), so every stage sees the errors of the
stages before it ("true sequential").

Options:
  act_order  quantize columns in order of decreasing H diagonal (largest
             activations first) so the important columns are rounded while the
             most later columns remain to absorb their error. With groups, the
             group scales are then fixed up front from the original weights
             ("static groups"), so the storage format is unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from nanoserve.model import causal_mask
from nanoserve.quantize import QuantLinear

STAGES = [["attn.wq", "attn.wk", "attn.wv"], ["attn.wo"], ["mlp.w_gate", "mlp.w_up"], ["mlp.w_down"]]


def _group_params(w: torch.Tensor, symmetric: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """w [rows, g] -> (scale [rows], zero [rows]), matching quantize_int4."""
    if symmetric:
        scale = (w.abs().amax(dim=1) / 7).clamp_min(1e-8)
        return scale, torch.full_like(scale, 8.0)
    lo, hi = w.amin(dim=1), w.amax(dim=1)
    scale = ((hi - lo) / 15).clamp_min(1e-8)
    return scale, torch.round(-lo / scale).clamp(0, 15)


def gptq_quantize_weight(W: torch.Tensor, H: torch.Tensor, group_size: int = 128, symmetric: bool = False,
                         act_order: bool = False, block_size: int = 128, percdamp: float = 0.01):
    """W [out, in], H [in, in] (sum of x xᵀ over calibration tokens; the scale doesn't matter).

    Returns (codes uint8 [out, in], scale [out, G], zero [out, G]) in the original column order,
    on the CPU. The math runs on the CPU: the column loop is thousands of tiny sequential steps,
    which a GPU runs slower than a CPU (about 4x slower on Apple MPS) because each one is a launch.
    """
    W = W.detach().float().cpu().clone()
    H = H.detach().float().cpu().clone()
    rows, cols = W.shape
    if cols % group_size or block_size % group_size:
        raise ValueError(f"in_features {cols} and block_size {block_size} must be multiples of {group_size}")
    G = cols // group_size

    dead = torch.diag(H) == 0  # inputs that are always zero: their weights don't matter
    H[dead, dead] = 1
    W[:, dead] = 0

    scale = torch.zeros(rows, G, device=W.device)
    zero = torch.zeros(rows, G, device=W.device)
    perm = None
    if act_order:
        # Static groups: scales come from the original weights, so each column keeps its group.
        for g in range(G):
            scale[:, g], zero[:, g] = _group_params(W[:, g * group_size:(g + 1) * group_size], symmetric)
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
        group_of = perm // group_size
    else:
        group_of = torch.arange(cols, device=W.device) // group_size

    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(cols, device=H.device)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)  # chol of H^-1

    codes = torch.zeros(rows, cols, dtype=torch.uint8, device=W.device)
    for i1 in range(0, cols, block_size):
        i2 = min(i1 + block_size, cols)
        W1, U1 = W[:, i1:i2].clone(), U[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)
        for i in range(i2 - i1):
            j = i1 + i
            if not act_order and j % group_size == 0:
                # Dynamic groups: scale from the current, already error-corrected weights.
                scale[:, j // group_size], zero[:, j // group_size] = _group_params(
                    W1[:, i:i + group_size], symmetric)
            g = group_of[j]
            s, z = scale[:, g], zero[:, g]
            w = W1[:, i]
            q = torch.round(w / s + z).clamp(0, 15)
            codes[:, j] = q.to(torch.uint8)
            err = (w - (q - z) * s) / U1[i, i]
            W1[:, i:] -= err.unsqueeze(1) * U1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ U[i1:i2, i2:]

    if act_order:
        codes = codes[:, torch.argsort(perm)]
    return codes, scale, zero


def calibration_batch(tokenizer, n_samples: int = 128, seq_len: int = 512, seed: int = 0) -> torch.Tensor:
    """n_samples random windows of seq_len tokens from WikiText-2 *train* (perplexity is measured on test)."""
    from pathlib import Path

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    root = Path(__file__).resolve().parents[1] / "data"
    path = root / "wikitext-2-raw-v1/train-00000-of-00001.parquet"
    if not path.exists():
        hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet",
                        repo_type="dataset", local_dir=root)
    text = "\n\n".join(pq.read_table(path).column("text").to_pylist())
    ids = torch.tensor(tokenizer.encode(text, add_special_tokens=False))
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(ids) - seq_len, (n_samples,), generator=g)
    return torch.stack([ids[s:s + seq_len] for s in starts])


class _StopForward(Exception):
    """Raised from a hook once the input it needs is recorded: the rest of the layer is skipped."""


def _get(layer: nn.Module, path: str) -> nn.Linear:
    obj = layer
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _set(layer: nn.Module, path: str, value: nn.Module) -> None:
    parent, name = path.rsplit(".", 1)
    setattr(_get(layer, parent), name, value)


@torch.no_grad()
def gptq_quantize_model(model: nn.Module, calib_ids: torch.Tensor, group_size: int = 128,
                        symmetric: bool = False, act_order: bool = False, batch_size: int = 8,
                        verbose: bool = False) -> nn.Module:
    """Replace every linear in the decoder layers with a GPTQ-calibrated INT4 QuantLinear, in place.

    calib_ids: [N, T] token ids. Activations for all N samples are kept for one layer at a
    time (N x T x hidden in the model dtype: 128 x 512 x 1536 bf16 = 200 MB for Qwen2.5-1.5B).
    """
    import time

    dev = next(model.parameters()).device
    N, T = calib_ids.shape
    positions = torch.arange(T, device=dev).expand(1, T)
    cos, sin = model.rope(positions)
    mask = causal_mask(T, dev)
    xs = [model.tok_emb(calib_ids[i:i + batch_size].to(dev)) for i in range(0, N, batch_size)]

    def run(layer):
        return [layer(x, cos, sin, mask) for x in xs]

    t0 = time.perf_counter()
    for li, layer in enumerate(model.layers):
        for stage in STAGES:
            mods = {name: _get(layer, name) for name in stage}
            # Modules in one stage share their input, so one Hessian serves them all.
            first = mods[stage[0]]
            H = torch.zeros(first.in_features, first.in_features, device=dev, dtype=torch.float32)

            def hook(_mod, inp):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                H.addmm_(x.T, x)
                raise _StopForward

            handle = first.register_forward_pre_hook(hook)
            for x in xs:
                try:
                    layer(x, cos, sin, mask)
                except _StopForward:
                    pass
            handle.remove()
            # GPTQ treats output rows independently given H, so modules sharing an input are
            # quantized as one stacked matrix: identical result, one pass over the columns.
            W = torch.cat([lin.weight for lin in mods.values()])
            codes, scale, zero = gptq_quantize_weight(W, H, group_size, symmetric, act_order)
            r = 0
            for name, lin in mods.items():
                n = lin.out_features
                q = QuantLinear.from_int4_codes(lin, codes[r:r + n], scale[r:r + n], zero[r:r + n], group_size)
                _set(layer, name, q)
                r += n
        xs = run(layer)  # inputs to the next layer, through the quantized one
        if verbose:
            print(f"  gptq layer {li + 1}/{len(model.layers)}  {time.perf_counter() - t0:6.1f}s", flush=True)
    del xs
    return model


def output_error(lin_w: torch.Tensor, deq_w: torch.Tensor, H: torch.Tensor) -> float:
    """tr((W - Q) H (W - Q)ᵀ): the summed squared output error over the calibration tokens."""
    D = (lin_w.float() - deq_w.float())
    return float(torch.einsum("oi,ij,oj->", D, H.float(), D))

