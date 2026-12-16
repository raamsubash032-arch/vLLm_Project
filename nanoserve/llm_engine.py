"""Phase 4 engine: continuous batching on the paged KV-cache.

    engine = LLMEngine.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", device="mps")
    engine.start()                                   # background engine loop
    req = engine.add_request(prompt_ids, SamplingParams(max_tokens=100), on_event=print)
    engine.abort(req.id)                             # e.g. the client disconnected

Each `step()`:

1. the scheduler picks this step's chunks (decodes, prompt chunks, readmitted requests);
2. chunks of more than one token (prefills) run as one padded forward pass, and
   single-token chunks (decodes) as another, so a 400-token prompt doesn't pad 60
   one-token decode rows out to 400;
3. every request whose chunk finished its token list samples a new token, streams
   it, and is finished (blocks freed) on a stop token or max_tokens.

The loop runs on one thread that owns the model and the cache. Other threads
only call add_request() and abort(), which go through a lock-protected inbox.
"""

from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass

import torch

from nanoserve.engine import GenerationResult, StreamEvent
from nanoserve.loader import load_model
from nanoserve.paged import PagedKVCache
from nanoserve.sampling import SamplingParams, sample
from nanoserve.scheduler import Request, ScheduledChunk, Scheduler, SchedulerConfig
from nanoserve.tokenizer import IncrementalDecoder, Tokenizer


@dataclass
class StepStats:
    t: float  # seconds since engine creation
    running: int
    waiting: int
    prefill_tokens: int
    decode_tokens: int
    blocks_used: int
    tokens_stored: int
    duration_s: float
    generated_total: int = 0  # cumulative tokens generated, for throughput over a window


class LLMEngine:
    def __init__(self, model, cfg, tokenizer: Tokenizer, device, dtype, *, kv_budget_bytes: int = 1 << 30,
                 num_blocks: int | None = None, block_size: int = 16, max_seq_len: int | None = None,
                 scheduler_config: SchedulerConfig | None = None, model_name: str = "model"):
        self.model, self.cfg, self.tokenizer = model, cfg, tokenizer
        self.device, self.dtype = torch.device(device), dtype
        self.model_name = model_name
        self.max_seq_len = max_seq_len or model.rope.cos.shape[0]
        if num_blocks is None:
            self.cache = PagedKVCache.from_memory_budget(cfg, kv_budget_bytes, block_size, device, dtype)
        else:
            self.cache = PagedKVCache(cfg, num_blocks, block_size, device, dtype)
        sc = scheduler_config or SchedulerConfig(watermark_blocks=max(1, self.cache.num_blocks // 100))
        self.scheduler = Scheduler(self.cache, sc)

        self._t0 = time.perf_counter()
        self._next_id = 0
        self._inbox: list[Request] = []
        self._inbox_lock = threading.Lock()
        self._wakeup = threading.Event()
        self._thread: threading.Thread | None = None
        self._stop = False
        self.history: deque[StepStats] = deque(maxlen=2000)  # recent steps, for /stats and the dashboard
        self.total_generated = 0
        self.total_steps = 0

    @classmethod
    def from_pretrained(cls, model_name: str, device, dtype=torch.bfloat16, max_seq_len: int = 4096, **kw):
        model, cfg, model_dir = load_model(model_name, device=device, dtype=dtype, max_positions=max_seq_len)
        return cls(model, cfg, Tokenizer(model_dir), device, dtype, model_name=model_name, **kw)

    @classmethod
    def from_engine(cls, engine, **kw):
        """Share the model already loaded by a Phase 2 Engine."""
        return cls(engine.model, engine.cfg, engine.tokenizer, engine.device, engine.dtype,
                   max_seq_len=engine.max_seq_len, model_name=engine.model_name, **kw)

    # ------------------------------------------------------------------ public API (any thread)

    def encode_prompt(self, prompt: str | None = None, messages: list[dict] | None = None) -> list[int]:
        if messages is not None:
            return self.tokenizer.encode_chat(messages)
        return self.tokenizer.encode(prompt or "")

    def add_request(self, prompt_ids: list[int], params: SamplingParams, on_event=None) -> Request:
        params.validate()
        if not prompt_ids:
            raise ValueError("empty prompt")
        total = len(prompt_ids) + params.max_tokens
        if total > self.max_seq_len:
            raise ValueError(f"prompt ({len(prompt_ids)} tokens) + max_tokens ({params.max_tokens}) "
                             f"exceeds max_seq_len ({self.max_seq_len})")
        if -(-total // self.cache.block_size) > self.cache.num_blocks:
            raise ValueError(f"request needs more KV blocks than the whole pool ({self.cache.num_blocks})")
        with self._inbox_lock:
            req = Request(
                id=self._next_id, prompt_ids=list(prompt_ids), params=params,
                stop_ids=set() if params.ignore_eos else set(self.cfg.eos_token_ids) | set(params.stop_token_ids),
                decoder=IncrementalDecoder(self.tokenizer), on_event=on_event,
                generator=(torch.Generator(device=self.device).manual_seed(params.seed)
                           if params.seed is not None else None),
            )
            self._next_id += 1
            self._inbox.append(req)
        self._wakeup.set()
        return req

    def abort(self, req: Request) -> None:
        req.abort_requested = True
        self._wakeup.set()

    def start(self) -> "LLMEngine":
        if self._thread is None:
            self._stop = False
            self._thread = threading.Thread(target=self._loop, daemon=True, name="nanoserve-engine")
            self._thread.start()
        return self

    def shutdown(self) -> None:
        self._stop = True
        self._wakeup.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def generate(self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams]) -> list[GenerationResult]:
        """Offline helper: submit everything, run steps on this thread until done."""
        plist = params if isinstance(params, list) else [params] * len(prompts)
        results: dict[int, GenerationResult] = {}

        def collect(rid):
            return lambda ev: results.__setitem__(rid, ev) if isinstance(ev, GenerationResult) else None

        reqs = [self.add_request(p, sp) for p, sp in zip(prompts, plist)]
        for r in reqs:
            r.on_event = collect(r.id)
        while len(results) < len(reqs):
            self.step()
        return [results[r.id] for r in reqs]

    def stats(self, window_s: float = 2.0) -> dict:
        """A snapshot for /stats and the dashboard. Called from HTTP threads: it only reads,
        and copies lists first, so a step running concurrently can't break it."""
        s = self.scheduler
        now = time.perf_counter()
        hist = list(self.history)
        recent = [h for h in hist if h.t >= now - self._t0 - window_s]
        if recent:
            # Tokens generated in the window, over the window (idle time counts, so it falls to 0 when idle).
            before = [h for h in hist if h.t < recent[0].t]
            start_total = before[-1].generated_total if before else 0
            tok_s = (recent[-1].generated_total - start_total) / window_s
            step_ms = 1000 * sum(h.duration_s for h in recent) / len(recent)
        else:
            tok_s, step_ms = 0.0, 0.0
        running, waiting = list(s.running), list(s.waiting)

        def describe(r, state):
            return {"id": r.id, "state": state, "prompt_tokens": len(r.prompt_ids),
                    "generated": len(r.output_ids), "max_tokens": r.params.max_tokens,
                    "preemptions": r.preemptions, "age_s": round(now - r.arrival, 2)}

        return {
            "model": self.model_name, "uptime_s": round(now - self._t0, 1),
            "running": len(running), "waiting": len(waiting),
            "max_num_seqs": s.config.max_num_seqs,
            "kv_blocks_total": self.cache.num_blocks, "kv_blocks_used": self.cache.allocated_blocks(),
            "kv_tokens_stored": self.cache.used_tokens(), "block_size": self.cache.block_size,
            "preemptions": s.num_preemptions, "tokens_generated": self.total_generated,
            "tokens_per_s": round(tok_s, 1), "step_ms": round(step_ms, 2), "steps": self.total_steps,
            "requests": [describe(r, "running") for r in running[:64]]
                        + [describe(r, "waiting") for r in waiting[:64]],
        }

    # ------------------------------------------------------------------ the loop (engine thread)

    def _loop(self) -> None:
        while not self._stop:
            try:
                busy = self.step()
            except Exception:
                # Don't let one bad step kill the thread and leave every client hanging:
                # fail the in-flight requests, free their blocks, keep serving.
                traceback.print_exc()
                self._fail_all("error")
                continue
            if not busy:
                self._wakeup.wait(timeout=0.5)
                self._wakeup.clear()

    def _fail_all(self, reason: str) -> None:
        now = time.perf_counter()
        for r in list(self.scheduler.running) + list(self.scheduler.waiting):
            if r in self.scheduler.waiting:
                self.scheduler.waiting.remove(r)
            self.scheduler.finish(r, reason)
            self._emit_result(r, now)

    @torch.inference_mode()
    def step(self) -> bool:
        """Run one scheduling step. Returns False if there was nothing to do."""
        with self._inbox_lock:
            for r in self._inbox:
                self.scheduler.add(r)
            self._inbox.clear()

        t_start = time.perf_counter()
        chunks, aborted = self.scheduler.schedule()
        for r in aborted:
            self._emit_result(r, t_start)
        if not chunks:
            return bool(aborted)

        prefill = [c for c in chunks if c.num_tokens > 1]
        decode = [c for c in chunks if c.num_tokens == 1]
        for group in (prefill, decode):
            if group:
                self._run_group(group)

        now = time.perf_counter()
        self.history.append(StepStats(
            t=now - self._t0, running=len(self.scheduler.running), waiting=len(self.scheduler.waiting),
            prefill_tokens=sum(c.num_tokens for c in prefill), decode_tokens=len(decode),
            blocks_used=self.cache.allocated_blocks(), tokens_stored=self.cache.used_tokens(),
            duration_s=now - t_start, generated_total=self.total_generated))
        self.total_steps += 1
        return True

    def _run_group(self, group: list[ScheduledChunk]) -> None:
        B, T = len(group), max(c.num_tokens for c in group)
        batch = torch.zeros(B, T, dtype=torch.long)
        for b, c in enumerate(group):
            r = c.request
            batch[b, : c.num_tokens] = torch.tensor(r.all_ids[r.num_computed: r.num_computed + c.num_tokens])
        completing = [c.completes for c in group]
        self.cache.prepare([c.request.id for c in group], [c.num_tokens for c in group])
        logits = self.model(batch.to(self.device), cache=self.cache, last_only=True)[:, -1]
        for c in group:
            c.request.num_computed += c.num_tokens

        rows = [b for b, done in enumerate(completing) if done]
        if not rows:
            return  # all chunks were mid-prompt: nothing to sample yet
        reqs = [group[b].request for b in rows]
        toks = self._sample(logits[rows], reqs)
        now = time.perf_counter()
        for r, tok in zip(reqs, toks):
            self._accept_token(r, tok, now)

    def _sample(self, logits: torch.Tensor, reqs: list[Request]) -> list[int]:
        p0 = reqs[0].params
        if all(r.params == p0 and r.generator is None for r in reqs):
            return sample(logits, p0).tolist()  # common case: one batched call, one sync
        out = []
        for i, r in enumerate(reqs):  # mixed settings or seeded requests: per row
            out.append(sample(logits[i: i + 1], r.params, r.generator).item())
        return out

    def _accept_token(self, r: Request, tok: int, now: float) -> None:
        if r.first_token_time is None:
            r.first_token_time = now
        if tok in r.stop_ids:
            self.scheduler.finish(r, "stop")
            self._emit_result(r, now)
            return
        r.output_ids.append(tok)
        r.token_times.append(now)
        self.total_generated += 1
        if r.on_event:
            r.on_event(StreamEvent(tok, r.decoder.push(tok)))
        if len(r.output_ids) >= r.params.max_tokens:
            self.scheduler.finish(r, "length")
            self._emit_result(r, now)

    def _emit_result(self, r: Request, now: float) -> None:
        times = r.token_times
        result = GenerationResult(
            token_ids=list(r.output_ids), text=self.tokenizer.decode(r.output_ids),
            finish_reason=r.finish_reason, prompt_tokens=len(r.prompt_ids),
            ttft_s=(r.first_token_time - r.arrival) if r.first_token_time else 0.0,
            total_s=now - r.arrival, itl_s=[b - a for a, b in zip(times, times[1:])],
            preemptions=r.preemptions,
        )
        if r.on_event:
            r.on_event(result)
