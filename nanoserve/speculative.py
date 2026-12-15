"""Speculative decoding: a small draft model guesses, the big target model checks.

At batch size 1, a decode step is bound by memory bandwidth and kernel launch
overhead, not by math: checking 5 tokens costs the target about as much as
producing 1. So:

1. the cheap **draft** model proposes k tokens, one at a time;
2. the **target** runs one forward pass over [last token, d1..dk], which gives
   its own next-token distribution at every one of those k+1 positions;
3. drafts are accepted left to right; the first rejection is replaced with a
   token from the target, and if all k pass, the target's distribution after dk
   gives one bonus token.

Each round yields between 1 and k+1 tokens for a single target forward pass.

**The output is not approximately the target's; it is the target's.**

* Greedy: draft d_i is accepted iff it equals the target's argmax there; the
  first mismatch is replaced by that argmax. Same tokens as running the target alone.
* Sampling (Leviathan et al. 2023, Chen et al. 2023): accept d_i ~ q with
  probability min(1, p(d_i) / q(d_i)); on rejection, sample from
  normalize(max(0, p - q)). The result is distributed exactly as p, whatever q is.
  A bad draft only lowers the acceptance rate, never the quality.

The KV-caches need no explicit rollback. They are indexed by position, so
entries written for rejected drafts are simply overwritten by the next round,
which starts at the first position that is still unverified.

Batch size 1, contiguous caches. Speculation pays off most where this engine is
slowest: one user, waiting on a long answer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from nanoserve.engine import GenerationResult
from nanoserve.model import KVCache
from nanoserve.sampling import SamplingParams, probs_from_logits


@dataclass
class SpecStats:
    rounds: int = 0  # target verification passes
    drafted: int = 0  # draft tokens proposed
    accepted: int = 0  # draft tokens the target accepted
    generated: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.drafted if self.drafted else 0.0

    @property
    def tokens_per_round(self) -> float:
        """Tokens produced per target forward pass (1.0 for plain decoding)."""
        return self.generated / self.rounds if self.rounds else 0.0


def verify_greedy(target_logits: torch.Tensor, drafts: torch.Tensor) -> tuple[int, int]:
    """target_logits [k+1, V], drafts [k] -> (number accepted a, next token).

    Done on the device; the single .tolist() at the end is the round's only sync.
    """
    k = drafts.shape[0]
    targ = target_logits.argmax(-1)  # [k+1]
    a = (targ[:k] == drafts).int().cumprod(0).sum()
    a_val, tok = torch.stack([a, targ[a]]).tolist()
    return a_val, tok


def verify_sampling(p: torch.Tensor, q: torch.Tensor, drafts: torch.Tensor,
                    generator: torch.Generator | None = None) -> tuple[int, int]:
    """Rejection sampling. p [k+1, V] target probs, q [k, V] draft probs, drafts [k].

    Returns (number accepted a, next token), with the next token drawn so that
    every emitted token is distributed exactly as the target's p.
    """
    k = drafts.shape[0]
    idx = torch.arange(k, device=p.device)
    p_d = p[idx, drafts]
    q_d = q[idx, drafts]
    u = torch.rand(k, device=p.device, generator=generator)
    accept = u * q_d < p_d  # u < p/q without dividing by a tiny q
    a = int(accept.int().cumprod(0).sum().item())
    if a < k:
        residual = (p[a] - q[a]).clamp_min(0)
        total = residual.sum()
        # p == q exactly leaves nothing to resample from; any rejection then had
        # probability 0, but guard against round-off anyway.
        dist = residual / total if total > 0 else p[a]
    else:
        dist = p[k]  # every draft accepted: bonus token from the target
    tok = int(torch.multinomial(dist, 1, generator=generator).item())
    return a, tok


class SpeculativeDecoder:
    def __init__(self, target, draft, device, dtype, k: int = 4, tokenizer=None):
        if target.cfg.vocab_size != draft.cfg.vocab_size:
            raise ValueError("draft and target must share a tokenizer / vocabulary")
        self.target, self.draft = target, draft
        self.device, self.dtype = torch.device(device), dtype
        self.k = k
        self.tokenizer = tokenizer
        self.eos = set(target.cfg.eos_token_ids)

    @torch.inference_mode()
    def generate(self, prompt_ids: list[int], params: SamplingParams,
                 k: int | None = None) -> tuple[GenerationResult, SpecStats]:
        params.validate()
        k = self.k if k is None else k
        greedy = params.temperature == 0
        gen = torch.Generator(device=self.device).manual_seed(params.seed) if params.seed is not None else None
        stop = set() if params.ignore_eos else self.eos | set(params.stop_token_ids)
        dev = self.device

        t0 = time.perf_counter()
        L0 = len(prompt_ids)
        cap = L0 + params.max_tokens + k + 1
        tcache = KVCache(self.target.cfg, 1, cap, dev, self.dtype)
        dcache = KVCache(self.draft.cfg, 1, cap, dev, self.dtype)

        # Invariant at the top of each round: both caches hold K/V for ids[:-1]
        # (the draft may hold less, tracked by draft_valid); ids[-1] is pending.
        ids = list(prompt_ids)
        if L0 > 1:
            head = torch.tensor([prompt_ids[:-1]], device=dev)
            self.target(head, cache=tcache, start_pos=0, last_only=True)
            self.draft(head, cache=dcache, start_pos=0, last_only=True)
        draft_valid = L0 - 1

        out: list[int] = []
        stats = SpecStats()
        ttft = None
        finish = "length"
        while True:
            L = len(ids)
            k_eff = min(k, params.max_tokens - len(out) - 1)  # never overshoot max_tokens

            # 1) Draft k_eff tokens. The first call also catches up on anything the
            #    draft hasn't seen (1 token usually, 2 after a fully accepted round).
            drafts, qs = [], []
            if k_eff > 0:
                feed = torch.tensor([ids[draft_valid:]], device=dev)
                logits = self.draft(feed, cache=dcache, start_pos=draft_valid, last_only=True)[:, -1]
                for i in range(k_eff):
                    if greedy:
                        d = logits.argmax(-1)
                    else:
                        q = probs_from_logits(logits, params)
                        qs.append(q[0])
                        d = torch.multinomial(q, 1, generator=gen)[:, 0]
                    drafts.append(d)
                    if i < k_eff - 1:
                        logits = self.draft(d.view(1, 1), cache=dcache, start_pos=L + i)[:, -1]
            drafts_t = torch.cat(drafts) if drafts else torch.empty(0, dtype=torch.long, device=dev)

            # 2) Target checks all of them in one forward pass.
            tin = torch.cat([torch.tensor([ids[-1]], device=dev), drafts_t]).view(1, -1)
            tlogits = self.target(tin, cache=tcache, start_pos=L - 1)[0]  # [k_eff+1, V]

            # 3) Accept a prefix of the drafts, plus one token from the target.
            if greedy:
                a, nxt = verify_greedy(tlogits, drafts_t)
            else:
                p = probs_from_logits(tlogits, params)
                a, nxt = verify_sampling(p, torch.stack(qs) if qs else p[:0], drafts_t, gen)
            new = drafts_t[:a].tolist() + [nxt]

            stats.rounds += 1
            stats.drafted += k_eff
            stats.accepted += a
            if k_eff > 0:
                draft_valid = L + min(k_eff - 1, a)
            if ttft is None:
                ttft = time.perf_counter() - t0

            done = False
            for tok in new:
                if tok in stop:
                    finish, done = "stop", True
                    break
                out.append(tok)
                ids.append(tok)
                if len(out) >= params.max_tokens:
                    done = True
                    break
            if done:
                break

        stats.generated = len(out)
        text = self.tokenizer.decode(out) if self.tokenizer else ""
        return GenerationResult(token_ids=out, text=text, finish_reason=finish, prompt_tokens=L0,
                                ttft_s=ttft, total_s=time.perf_counter() - t0), stats
