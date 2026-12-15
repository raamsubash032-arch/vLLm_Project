"""A Llama-style decoder-only transformer, written by hand.

Pieces, in the order a token meets them:

    token ids -> embedding
      -> N x [ RMSNorm -> attention (RoPE, grouped-query) -> residual add
               RMSNorm -> SwiGLU MLP                       -> residual add ]
    -> final RMSNorm -> lm_head -> logits

Shapes use B = batch, T = sequence length, H = query heads, K = key/value heads,
D = head dim, C = hidden size.

Without a cache, ``forward`` runs the whole sequence (Phase 1). With a
``KVCache`` it runs only new tokens at ``start_pos`` and reads earlier keys and
values from the cache (Phase 2). Phase 3 swaps the contiguous cache for a paged one.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanoserve import kernels
from nanoserve.config import ModelConfig


# --------------------------------------------------------------------------- norms


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * weight.

    Unlike LayerNorm there is no mean subtraction and no bias. The statistic is
    computed in float32 even for bf16/fp16 inputs, matching the reference models.
    """

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


# --------------------------------------------------------------------------- RoPE


def rope_inv_freq(cfg: ModelConfig) -> torch.Tensor:
    """Per-pair rotation frequencies: theta^(-2i/D) for i in [0, D/2).

    Supports Llama 3's frequency-dependent "llama3" scaling, which stretches the
    low frequencies (long wavelengths) for longer context and leaves the high
    frequencies alone, blending smoothly in between.
    """
    d = cfg.head_dim
    # float32 on purpose: the reference implementation does this in float32, and matching it
    # bit-for-bit (rather than being "more precise" in float64) is what makes logits identical.
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d))

    scaling = cfg.rope_scaling
    if not scaling:
        return inv_freq.float()

    kind = scaling.get("rope_type", scaling.get("type"))
    if kind == "linear":
        return (inv_freq / scaling["factor"]).float()
    if kind == "llama3":
        factor = scaling["factor"]
        low_ff = scaling["low_freq_factor"]
        high_ff = scaling["high_freq_factor"]
        old_ctx = scaling["original_max_position_embeddings"]
        low_freq_wavelen = old_ctx / low_ff
        high_freq_wavelen = old_ctx / high_ff

        wavelen = 2 * math.pi / inv_freq
        scaled = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
        smooth = (old_ctx / wavelen - low_ff) / (high_ff - low_ff)
        blended = (1 - smooth) * scaled / factor + smooth * scaled
        is_medium = (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen)
        return torch.where(is_medium, blended, scaled).float()
    raise NotImplementedError(f"rope scaling type {kind!r} is not supported")


class RotaryEmbedding(nn.Module):
    """Precomputes cos/sin tables and looks them up by absolute position."""

    def __init__(self, cfg: ModelConfig, max_positions: int | None = None):
        super().__init__()
        max_positions = max_positions or cfg.max_position_embeddings
        inv_freq = rope_inv_freq(cfg)  # [D/2]
        t = torch.arange(max_positions, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [P, D/2]
        # The reference models rotate the pair (x[i], x[i + D/2]), not (x[2i], x[2i+1]),
        # so the table is the D/2 frequencies repeated twice.
        emb = torch.cat([freqs, freqs], dim=-1)  # [P, D]
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: [B, T] -> cos/sin: [B, 1, T, D] (broadcast over heads)
        return self.cos[positions].unsqueeze(1), self.sin[positions].unsqueeze(1)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each (x[i], x[i+D/2]) pair by angle position * inv_freq[i]."""
    dtype = x.dtype
    x = x.float()
    return (x * cos + rotate_half(x) * sin).to(dtype)


# --------------------------------------------------------------------------- attention


class Attention(nn.Module):
    """Causal self-attention with grouped-query attention (GQA).

    H query heads share K key/value heads in groups of H/K. That shrinks the
    KV-cache by H/K (7x for Qwen2.5-0.5B: 14 query heads, 2 KV heads), which is
    what makes it matter so much for serving.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.num_heads
        self.n_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.group = cfg.num_queries_per_kv
        bias = cfg.attention_bias
        self.wq = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=bias)
        self.wk = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=bias)
        self.wv = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=bias)
        self.wo = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,  # [B, T, C]
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None,  # additive, broadcastable to [B, H, T, Tk]
        cache: "KVCache | None" = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # [B, K, T, D]
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # [B, K, T, D]

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if cache is not None:
            # Store this step's keys/values, then attend over everything cached so far.
            # Keys are cached *after* RoPE, so old entries never need re-rotating.
            k, v = cache.update(layer_idx, k, v, start_pos)  # [B, K, start_pos + T, D]

        out = attention(q, k, v, mask, self.group)  # [B, H, T, D]
        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        return self.wo(out)


def attention(
    q: torch.Tensor,  # [B, H, Tq, D]
    k: torch.Tensor,  # [B, K, Tk, D]
    v: torch.Tensor,  # [B, K, Tk, D]
    mask: torch.Tensor | None,
    group: int,
) -> torch.Tensor:
    """Plain scaled dot-product attention, softmax(QK^T / sqrt(D) + mask) V.

    Written out instead of calling F.scaled_dot_product_attention so every step
    is visible. Later phases swap this for paged / fused kernels and test them
    against this function.
    """
    if group > 1:
        # Each KV head serves `group` consecutive query heads.
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])  # [B, H, Tq, Tk]
    if mask is not None:
        scores = scores + mask
    probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
    return probs @ v


def causal_mask(T: int, device, dtype=torch.float32, start_pos: int = 0) -> torch.Tensor:
    """[1, 1, T, start_pos + T] additive mask: 0 where a query may look, -inf where it may not.

    Query i sits at absolute position start_pos + i and may see keys 0 .. start_pos + i.
    With start_pos = 0 this is the usual lower-triangular mask.
    """
    m = torch.full((T, start_pos + T), float("-inf"), device=device, dtype=dtype).triu(start_pos + 1)
    return m[None, None]


# --------------------------------------------------------------------------- KV-cache


class KVCache:
    """Contiguous, preallocated key/value cache: one [B, K, max_len, D] slab per layer.

    Without it, generating token t re-computes keys and values for all t-1 earlier
    tokens (O(T^2) work over a generation). With it, each step projects only the
    new token and reads the rest from here.

    The catch, and the reason for Phase 3: every sequence reserves max_len slots
    up front, whether it ends up using 20 tokens or 2,000. Paged attention fixes
    that by handing out small blocks on demand.
    """

    def __init__(self, cfg: ModelConfig, batch_size: int, max_len: int, device, dtype):
        shape = (cfg.num_layers, batch_size, cfg.num_kv_heads, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len
        self.length = 0  # number of positions filled (same for every row in Phase 2)

    def begin_forward(self, B: int, T: int, start_pos: int, device):
        """Positions [B, T] and additive mask for tokens start_pos .. start_pos+T-1.

        Every cache type answers this, so the model never needs to know which one it has.
        """
        positions = torch.arange(start_pos, start_pos + T, device=device).expand(B, T)
        # A single new token may attend to every cached position, so it needs no mask.
        mask = causal_mask(T, device, start_pos=start_pos) if T > 1 else None
        self.length = start_pos + T
        return positions, mask

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor, start_pos: int):
        end = start_pos + k.shape[2]
        if end > self.max_len:
            raise ValueError(f"KV-cache overflow: need {end} positions, have {self.max_len}")
        self.k[layer, :, :, start_pos:end] = k
        self.v[layer, :, :, start_pos:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2

    @staticmethod
    def bytes_per_token(cfg: ModelConfig, dtype=torch.bfloat16) -> int:
        """K and V, every layer, every KV head: 2 * L * K * D * bytes."""
        return 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * torch.finfo(dtype).bits // 8


# --------------------------------------------------------------------------- MLP


class SwiGLU(nn.Module):
    """down( silu(gate(x)) * up(x) ): the gated MLP used by Llama and Qwen."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w_up = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w_down = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# --------------------------------------------------------------------------- blocks


class DecoderLayer(nn.Module):
    """Pre-norm residual block: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, mask, cache=None, layer_idx=0, start_pos=0):
        if kernels.use_triton_for(x):
            # Same math, with the residual add fused into the following RMSNorm (Triton, CUDA only).
            from nanoserve.kernels.rmsnorm import add_rmsnorm

            normed, _ = add_rmsnorm(x, None, self.attn_norm.weight, self.attn_norm.eps)
            h = self.attn(normed, cos, sin, mask, cache, layer_idx, start_pos)
            normed, x = add_rmsnorm(h, x, self.mlp_norm.weight, self.mlp_norm.eps)
            return x + self.mlp(normed)
        x = x + self.attn(self.attn_norm(x), cos, sin, mask, cache, layer_idx, start_pos)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig, max_positions: int | None = None):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rope = RotaryEmbedding(cfg, max_positions)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        cache=None,  # KVCache, PagedKVCache, or None
        start_pos: int = 0,
        last_only: bool = False,
    ) -> torch.Tensor:
        """input_ids: [B, T] -> logits [B, T, vocab] (or [B, 1, vocab] with last_only).

        Without a cache this is a full forward pass over the sequence. With a
        contiguous KVCache, input_ids are the tokens at positions
        start_pos .. start_pos+T-1: the whole prompt for prefill, then one token
        per decode step. A PagedKVCache ignores start_pos: each row is a different
        sequence with its own length, described by ``cache.prepare(...)``.
        """
        B, T = input_ids.shape
        if cache is None:
            positions = torch.arange(T, device=input_ids.device).expand(B, T)
            mask = causal_mask(T, input_ids.device) if T > 1 else None
        else:
            positions, mask = cache.begin_forward(B, T, start_pos, input_ids.device)
        x = self.tok_emb(input_ids)
        cos, sin = self.rope(positions)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, mask, cache, i, start_pos)
        if last_only:
            # Skip the vocab projection for prompt positions we won't sample from.
            # With padded rows (paged batches) each row's last real token is at its own index.
            last = getattr(cache, "last_token_index", None)
            x = x[:, -1:] if last is None else x[torch.arange(B, device=x.device), last].unsqueeze(1)
        return self.lm_head(self.norm(x))

    @torch.inference_mode()
    def generate_naive(self, input_ids: torch.Tensor, max_new_tokens: int, stop_ids=()) -> torch.Tensor:
        """Greedy decoding that re-runs the full sequence every step: O(T^2) work per token.

        This is the slow baseline that Phase 2's KV-cache removes. Batch size 1.
        """
        ids = input_ids
        for _ in range(max_new_tokens):
            next_id = self(ids)[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, next_id], dim=1)
            if next_id.item() in stop_ids:
                break
        return ids
