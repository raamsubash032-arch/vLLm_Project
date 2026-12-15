"""Continuous-batching scheduler: decides, every step, which tokens to compute.

Static batching (Phase 3) starts a batch together and runs it until the
*longest* sequence finishes. Short answers finish early and their slots sit
idle, and a request that arrives mid-batch waits for the whole batch.
Continuous (iteration-level) batching re-plans after every forward pass:

* finished sequences leave immediately, and their KV blocks return to the pool;
* waiting requests join as soon as there are blocks and batch slots for them;
* long prompts are prefilled in chunks (`max_prefill_tokens` per step), so one
  2,000-token prompt can't freeze every other user's stream for a whole step;
* if the KV pool runs out, the newest running request is **preempted**: its
  blocks are freed and it goes back to the front of the queue. When it is
  readmitted, its prompt *and* the tokens it already generated are prefilled
  again ("recompute" preemption). It loses time, not output.

One idea makes this simple: every request is "a list of token ids, the first
`num_computed` of which have K/V in the cache". A step computes the next chunk
of uncomputed tokens. For a fresh prompt the chunk is (part of) the prompt; for
a decoding request it is the one token sampled last step; for a preempted one it
is prompt + output so far. When a request's chunk reaches its last token, the
engine samples a new token for it. The scheduler never special-cases any of these.

This module only does bookkeeping (no tensors), so the policy is easy to test.
"""

from __future__ import annotations

import enum
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import torch

from nanoserve.paged import PagedKVCache
from nanoserve.sampling import SamplingParams
from nanoserve.tokenizer import IncrementalDecoder


class State(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass(eq=False)
class Request:
    id: int
    prompt_ids: list[int]
    params: SamplingParams
    stop_ids: set[int]
    decoder: IncrementalDecoder
    on_event: Callable | None = None  # called from the engine thread with StreamEvent / GenerationResult
    arrival: float = field(default_factory=time.perf_counter)
    generator: torch.Generator | None = None

    output_ids: list[int] = field(default_factory=list)
    num_computed: int = 0  # tokens of all_ids whose K/V are in the cache
    state: State = State.WAITING
    finish_reason: str | None = None
    first_token_time: float | None = None
    token_times: list[float] = field(default_factory=list)
    preemptions: int = 0
    abort_requested: bool = False  # set from any thread; acted on at the next step

    @property
    def all_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def remaining(self) -> int:
        """Tokens not yet in the KV-cache: 1 while decoding, more while (re)prefilling."""
        return self.num_tokens - self.num_computed


@dataclass
class ScheduledChunk:
    request: Request
    num_tokens: int  # how many of request.all_ids[num_computed:] to compute this step

    @property
    def completes(self) -> bool:
        """After this chunk the request is fully computed, so it samples a token."""
        return self.request.num_computed + self.num_tokens == self.request.num_tokens


@dataclass
class SchedulerConfig:
    max_num_seqs: int = 64  # most requests in the running batch
    max_prefill_tokens: int = 512  # prompt tokens computed per step, across all requests
    watermark_blocks: int = 0  # keep this many blocks free when admitting new requests


class Scheduler:
    def __init__(self, cache: PagedKVCache, config: SchedulerConfig):
        self.cache = cache
        self.config = config
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []  # in admission order: oldest first
        self.num_preemptions = 0

    def add(self, req: Request) -> None:
        self.waiting.append(req)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> tuple[list[ScheduledChunk], list[Request]]:
        """Plan one step. Returns (chunks to compute, requests that were aborted).

        Order of priority: requests already running (oldest first), then waiting
        requests in arrival order. A waiting request is never skipped for a later
        one that happens to fit (no starvation of long prompts).
        """
        aborted = self._drop_aborted()
        cache, cfg = self.cache, self.config
        free = cache.allocator.num_free
        prefill_budget = cfg.max_prefill_tokens
        chunks: list[ScheduledChunk] = []
        preempted_before = self.num_preemptions

        # 1) Running requests. Each needs its next chunk's blocks; if the pool can't
        #    cover it, preempt the newest running request until it can.
        i = 0
        while i < len(self.running):
            req = self.running[i]
            n = 1 if req.remaining == 1 else min(req.remaining, prefill_budget)
            if n == 0:  # out of prefill budget this step; keep its place
                i += 1
                continue
            need = cache.blocks_needed(req.id, n)
            while need > free and self.running[-1] is not req:
                free += self._preempt(self.running[-1])
            if need > free:  # even alone it doesn't fit: preempt itself
                self._preempt(req)
                break
            free -= need
            if n > 1 or req.remaining > 1:
                prefill_budget -= n
            chunks.append(ScheduledChunk(req, n))
            i += 1

        # 2) Admit waiting requests while there are seats, prefill budget and blocks.
        #    Not in a step that just preempted: memory is tight, and readmitting would thrash.
        while self.num_preemptions == preempted_before and self.waiting and len(self.running) < cfg.max_num_seqs and prefill_budget > 0:
            req = self.waiting[0]
            n = min(req.remaining, prefill_budget)
            need = -(-(req.num_computed + n) // cache.block_size)  # ceil; a new seq owns no blocks
            if need + cfg.watermark_blocks > free:
                break
            self.waiting.popleft()
            cache.add_sequence(req.id)
            req.state = State.RUNNING
            self.running.append(req)
            free -= need
            prefill_budget -= n
            chunks.append(ScheduledChunk(req, n))

        return chunks, aborted

    def finish(self, req: Request, reason: str) -> None:
        req.state = State.FINISHED
        req.finish_reason = reason
        if req in self.running:
            self.running.remove(req)
            self.cache.free_sequence(req.id)

    # ------------------------------------------------------------------ internals

    def _preempt(self, req: Request) -> int:
        """Free a running request's blocks and put it back at the front of the queue."""
        freed = len(self.cache.block_tables[req.id])
        self.cache.free_sequence(req.id)
        self.running.remove(req)
        req.num_computed = 0
        req.state = State.WAITING
        req.preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(req)
        return freed

    def _drop_aborted(self) -> list[Request]:
        aborted = [r for r in self.running if r.abort_requested] + [r for r in self.waiting if r.abort_requested]
        for r in aborted:
            if r in self.waiting:
                self.waiting.remove(r)
            self.finish(r, "cancelled")
        return aborted
