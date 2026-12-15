"""Phase 3 engine: many sequences decoded together on a paged KV-cache.

This is *static* batching: a batch starts together and runs until its last
sequence finishes. Paging already helps here: a sequence that stops early hands
its blocks back immediately, and nothing reserves room for tokens it never
generates. What it can't do yet is let a *new* request use those freed blocks
mid-batch: that's Phase 4's continuous batching, which reuses this
prepare -> forward -> sample -> free loop with a scheduler in front.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from nanoserve.engine import Engine, GenerationResult
from nanoserve.paged import PagedKVCache
from nanoserve.sampling import SamplingParams, sample
from nanoserve.tokenizer import Tokenizer


@dataclass
class BatchResult:
    results: list[GenerationResult]
    total_s: float
    prefill_s: float
    steps: int  # decode steps after prefill
    peak_blocks: int  # most KV blocks in use at once
    peak_tokens: int  # most tokens stored at once
    block_size: int
    timeline: list[dict] = field(default_factory=list)  # per step: active seqs, blocks, tokens

    @property
    def generated_tokens(self) -> int:
        return sum(r.completion_tokens for r in self.results)

    @property
    def throughput(self) -> float:
        """Generated tokens per second across the whole batch."""
        return self.generated_tokens / self.total_s

    @property
    def peak_utilization(self) -> float:
        """Real tokens / allocated slots at the busiest moment."""
        return self.peak_tokens / (self.peak_blocks * self.block_size) if self.peak_blocks else 1.0


class PagedEngine:
    def __init__(self, model, cfg, tokenizer: Tokenizer, device, dtype, *, num_blocks: int | None = None,
                 kv_budget_bytes: int | None = None, block_size: int = 16, max_seq_len: int | None = None):
        self.model, self.cfg, self.tokenizer = model, cfg, tokenizer
        self.device, self.dtype = torch.device(device), dtype
        self.max_seq_len = max_seq_len or model.rope.cos.shape[0]
        if num_blocks is None:
            if kv_budget_bytes is None:
                raise ValueError("give num_blocks or kv_budget_bytes")
            self.cache = PagedKVCache.from_memory_budget(cfg, kv_budget_bytes, block_size, device, dtype)
        else:
            self.cache = PagedKVCache(cfg, num_blocks, block_size, device, dtype)
        self._next_id = 0

    @classmethod
    def from_engine(cls, engine: Engine, **kw) -> "PagedEngine":
        """Share an already-loaded model with a Phase 2 Engine."""
        return cls(engine.model, engine.cfg, engine.tokenizer, engine.device, engine.dtype,
                   max_seq_len=engine.max_seq_len, **kw)

    @torch.inference_mode()
    def generate_batch(self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams]) -> BatchResult:
        n = len(prompts)
        plist = params if isinstance(params, list) else [params] * n
        for prompt, p in zip(prompts, plist):
            p.validate()
            if not prompt or len(prompt) + p.max_tokens > self.max_seq_len:
                raise ValueError(f"prompt of {len(prompt)} tokens + max_tokens {p.max_tokens} "
                                 f"doesn't fit max_seq_len {self.max_seq_len}")
        same_params = all(p == plist[0] for p in plist)
        seed = plist[0].seed
        gen = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        stops = [set() if p.ignore_eos else set(self.cfg.eos_token_ids) | set(p.stop_token_ids) for p in plist]

        cache = self.cache
        ids = list(range(self._next_id, self._next_id + n))
        self._next_id += n
        for s in ids:
            cache.add_sequence(s)

        t0 = time.perf_counter()
        outputs: list[list[int]] = [[] for _ in range(n)]
        results: list[GenerationResult | None] = [None] * n
        peak_blocks = peak_tokens = 0
        timeline = []

        def track(active_count: int):
            nonlocal peak_blocks, peak_tokens
            peak_blocks = max(peak_blocks, cache.allocated_blocks())
            peak_tokens = max(peak_tokens, cache.used_tokens())
            timeline.append({"t": time.perf_counter() - t0, "active": active_count,
                             "blocks": cache.allocated_blocks(), "tokens": cache.used_tokens()})

        try:
            # Prefill every prompt in one padded forward pass.
            lens = [len(p) for p in prompts]
            batch = torch.zeros(n, max(lens), dtype=torch.long)
            for b, p in enumerate(prompts):
                batch[b, : len(p)] = torch.tensor(p)
            cache.prepare(ids, lens)
            logits = self.model(batch.to(self.device), cache=cache, last_only=True)[:, -1]
            track(n)
            prefill_s = None
            active = list(range(n))  # row indices still generating
            steps = 0

            while True:
                if same_params:
                    toks = sample(logits, plist[0], gen).tolist()
                else:
                    toks = [sample(logits[i:i + 1], plist[r], gen).item() for i, r in enumerate(active)]
                now = time.perf_counter()
                if prefill_s is None:
                    prefill_s = now - t0  # first token of every sequence: the batch's TTFT

                still = []
                for r, tok in zip(active, toks):
                    finish = None
                    if tok in stops[r]:
                        finish = "stop"
                    else:
                        outputs[r].append(tok)
                        if len(outputs[r]) >= plist[r].max_tokens:
                            finish = "length"
                    if finish:
                        cache.free_sequence(ids[r])  # blocks go back to the pool right away
                        results[r] = GenerationResult(
                            token_ids=outputs[r], text=self.tokenizer.decode(outputs[r]), finish_reason=finish,
                            prompt_tokens=lens[r], ttft_s=prefill_s, total_s=now - t0)
                    else:
                        still.append(r)
                active = still
                if not active:
                    break

                last = torch.tensor([[outputs[r][-1]] for r in active], device=self.device)
                cache.prepare([ids[r] for r in active], [1] * len(active))
                logits = self.model(last, cache=cache)[:, -1]
                steps += 1
                track(len(active))
        finally:
            for s in ids:  # on error, don't leak blocks
                if s in cache.block_tables:
                    cache.free_sequence(s)

        return BatchResult(results=results, total_s=time.perf_counter() - t0, prefill_s=prefill_s,
                           steps=steps, peak_blocks=peak_blocks, peak_tokens=peak_tokens,
                           block_size=cache.block_size, timeline=timeline)
