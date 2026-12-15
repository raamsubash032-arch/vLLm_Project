"""Turning logits into the next token: greedy, temperature, top-k, top-p."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0  # 0 means greedy (argmax)
    top_k: int = 0  # 0 means no top-k filter
    top_p: float = 1.0  # 1 means no nucleus filter
    seed: int | None = None
    stop_token_ids: list[int] = field(default_factory=list)  # added to the model's EOS ids
    ignore_eos: bool = False  # keep generating past EOS (useful for benchmarks)

    def validate(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")


def sample(logits: torch.Tensor, p: SamplingParams, generator: torch.Generator | None = None) -> torch.Tensor:
    """logits: [B, V] -> token ids [B]."""
    if p.temperature == 0:
        return logits.argmax(-1)
    return torch.multinomial(probs_from_logits(logits, p), 1, generator=generator).squeeze(-1)


def probs_from_logits(logits: torch.Tensor, p: SamplingParams) -> torch.Tensor:
    """The distribution `sample` draws from: temperature, then top-k, then top-p. [..., V] -> [..., V].

    Speculative decoding needs these probabilities, not just a sample, to decide
    whether to accept a draft token. Requires temperature > 0.
    """
    shape = logits.shape
    logits = logits.reshape(-1, shape[-1]).float() / p.temperature
    if p.top_k > 0:
        kth = torch.topk(logits, min(p.top_k, logits.shape[-1]), dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if p.top_p < 1.0:
        sorted_logits, order = logits.sort(dim=-1, descending=True)
        sorted_probs = sorted_logits.softmax(-1)
        # Drop a token if the tokens ranked above it already cover top_p of the mass.
        # (The top token is always kept, since nothing ranks above it.)
        drop = (sorted_probs.cumsum(-1) - sorted_probs) >= p.top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return logits.softmax(-1).reshape(shape)
