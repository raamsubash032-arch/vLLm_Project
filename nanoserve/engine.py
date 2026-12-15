"""Phase 2 engine: one request at a time, KV-cached, streamed token by token.

A request goes through two stages:

* prefill: the whole prompt in one forward pass. This fills the KV-cache and
  yields the first token. Its latency is the time-to-first-token (TTFT).
* decode: one forward pass per new token, reading earlier keys/values from the
  cache. Its speed is the inter-token latency.

The engine runs one request at a time behind a lock. While one user's 500-token
answer is generating, everyone else waits; the GPU spends each decode step
multiplying a single row through the weights. Phase 4's continuous batching
fixes this.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Iterator

import torch

from nanoserve.loader import load_model
from nanoserve.model import KVCache
from nanoserve.sampling import SamplingParams, sample
from nanoserve.tokenizer import IncrementalDecoder, Tokenizer


@dataclass
class StreamEvent:
    token_id: int
    text: str  # new text since the previous event (may be "" mid-character)


@dataclass
class GenerationResult:
    token_ids: list[int]
    text: str
    finish_reason: str  # "stop" (stop token), "length" (max_tokens), "cancelled" (client went away) or "error"
    prompt_tokens: int
    ttft_s: float  # request start -> first token sampled
    total_s: float
    itl_s: list[float] = field(default_factory=list)  # gaps between consecutive tokens (Phase 4)
    preemptions: int = 0  # times the scheduler evicted and recomputed this request (Phase 4)

    @property
    def completion_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def decode_tokens_per_s(self) -> float:
        """Speed after the first token, the steady-state decode rate."""
        n = self.completion_tokens - 1
        dt = self.total_s - self.ttft_s
        return n / dt if n > 0 and dt > 0 else 0.0

    def usage(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }

    def timings(self) -> dict:
        return {
            "ttft_ms": round(self.ttft_s * 1000, 2),
            "total_ms": round(self.total_s * 1000, 2),
            "decode_tokens_per_s": round(self.decode_tokens_per_s, 2),
        }


class Engine:
    def __init__(self, model_name: str, device: str | torch.device, dtype: torch.dtype = torch.bfloat16,
                 max_seq_len: int = 4096):
        self.device = torch.device(device)
        self.dtype = dtype
        self.model, self.cfg, model_dir = load_model(model_name, device=self.device, dtype=dtype,
                                                     max_positions=max_seq_len)
        self.max_seq_len = self.model.rope.cos.shape[0]
        self.tokenizer = Tokenizer(model_dir)
        self.model_name = model_name
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ public API

    def generate_stream(self, prompt_ids: list[int], params: SamplingParams,
                        cancel: threading.Event | None = None) -> Iterator[StreamEvent | GenerationResult]:
        """Yield a StreamEvent per generated token, then one GenerationResult.

        Requests are served one at a time: a second caller blocks here until the
        first finishes. Setting `cancel` stops generation at the next step.

        Consume this to the end (or close it): a half-consumed generator keeps
        holding the engine lock. The server runs it in a worker thread for that reason.
        """
        params.validate()
        if not prompt_ids:
            raise ValueError("empty prompt")
        if len(prompt_ids) + params.max_tokens > self.max_seq_len:
            raise ValueError(f"prompt ({len(prompt_ids)}) + max_tokens ({params.max_tokens}) "
                             f"exceeds max_seq_len ({self.max_seq_len})")
        with self._lock:
            yield from self._run(prompt_ids, params, cancel)

    def generate(self, prompt_ids: list[int], params: SamplingParams) -> GenerationResult:
        result = None
        for ev in self.generate_stream(prompt_ids, params):
            if isinstance(ev, GenerationResult):
                result = ev
        return result

    def encode_prompt(self, prompt: str | None = None, messages: list[dict] | None = None) -> list[int]:
        if messages is not None:
            return self.tokenizer.encode_chat(messages)
        return self.tokenizer.encode(prompt or "")

    # ------------------------------------------------------------------ the loop

    @torch.inference_mode()
    def _run(self, prompt_ids: list[int], p: SamplingParams, cancel: threading.Event | None = None):
        t0 = time.perf_counter()
        cancelled = cancel.is_set if cancel is not None else (lambda: False)
        if cancelled():  # the client left while we were waiting for the lock
            yield GenerationResult([], "", "cancelled", len(prompt_ids), 0.0, 0.0)
            return
        stop = set() if p.ignore_eos else set(self.cfg.eos_token_ids) | set(p.stop_token_ids)
        gen = None
        if p.seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(p.seed)

        # Reserve exactly what this request can use. (Phase 3 replaces this with blocks.)
        cache = KVCache(self.cfg, 1, len(prompt_ids) + p.max_tokens, self.device, self.dtype)
        decoder = IncrementalDecoder(self.tokenizer)

        ids = torch.tensor([prompt_ids], device=self.device)
        logits = self.model(ids, cache=cache, start_pos=0, last_only=True)  # prefill
        pos = len(prompt_ids)

        out: list[int] = []
        ttft = None
        finish = "length"
        while True:
            tok = sample(logits[:, -1], p, gen)
            tok_id = tok.item()  # syncs with the GPU: we need the value to stream and to check stop
            if ttft is None:
                ttft = time.perf_counter() - t0
            if tok_id in stop:
                finish = "stop"
                break
            out.append(tok_id)
            yield StreamEvent(tok_id, decoder.push(tok_id))
            if len(out) >= p.max_tokens:
                break
            if cancelled():
                finish = "cancelled"
                break
            logits = self.model(tok.view(1, 1), cache=cache, start_pos=pos)  # decode step
            pos += 1

        yield GenerationResult(
            token_ids=out, text=self.tokenizer.decode(out), finish_reason=finish,
            prompt_tokens=len(prompt_ids), ttft_s=ttft, total_s=time.perf_counter() - t0,
        )
