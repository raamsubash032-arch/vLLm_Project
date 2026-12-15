"""Phase 4 tests: continuous batching must change *when* tokens are computed, never *which*."""

import sys
import threading
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanoserve.engine import GenerationResult, StreamEvent  # noqa: E402
from nanoserve.llm_engine import LLMEngine  # noqa: E402
from nanoserve.model import KVCache, Transformer  # noqa: E402
from nanoserve.sampling import SamplingParams  # noqa: E402
from nanoserve.scheduler import SchedulerConfig  # noqa: E402
from test_engine import MODEL, real_model  # noqa: E402
from test_model import TINY  # noqa: E402


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(f"<{i}>" for i in ids)


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return Transformer(TINY).eval()


def make_engine(model, num_blocks=64, block_size=4, **sched):
    return LLMEngine(model, TINY, FakeTokenizer(), "cpu", torch.float32, num_blocks=num_blocks,
                     block_size=block_size, max_seq_len=128, scheduler_config=SchedulerConfig(**sched))


@torch.no_grad()
def reference(model, prompt, n):
    """Greedy, alone, contiguous cache: the answer every schedule must reproduce."""
    cache = KVCache(TINY, 1, len(prompt) + n, "cpu", torch.float32)
    logits = model(torch.tensor([prompt]), cache=cache, start_pos=0, last_only=True)
    out = []
    for _ in range(n):
        tok = logits[0, -1].argmax().item()
        out.append(tok)
        logits = model(torch.tensor([[tok]]), cache=cache, start_pos=len(prompt) + len(out) - 1)
    return out


def prompts_and_lengths(seed=0, n=6):
    g = torch.Generator().manual_seed(seed)
    prompts = [torch.randint(0, TINY.vocab_size, (int(L),), generator=g).tolist()
               for L in torch.randint(3, 21, (n,), generator=g)]
    new = [int(x) for x in torch.randint(2, 16, (n,), generator=g)]
    return prompts, new


def collector():
    results, streamed = {}, {}

    def make(rid):
        def on_event(ev):
            if isinstance(ev, GenerationResult):
                results[rid] = ev
            else:
                streamed.setdefault(rid, []).append(ev.token_id)
        return on_event
    return results, streamed, make


def test_staggered_arrivals_and_chunked_prefill_match_reference(tiny):
    prompts, new = prompts_and_lengths()
    eng = make_engine(tiny, max_prefill_tokens=7, max_num_seqs=4)  # force chunking and queueing
    results, streamed, make = collector()
    reqs = []
    for i, (p, n) in enumerate(zip(prompts, new)):
        r = eng.add_request(p, SamplingParams(max_tokens=n, ignore_eos=True))
        r.on_event = make(r.id)
        reqs.append(r)
        for _ in range(i % 3):  # new requests arrive while others are mid-flight
            eng.step()
    while eng.scheduler.has_work() or eng._inbox:
        eng.step()

    for r, p, n in zip(reqs, prompts, new):
        assert results[r.id].token_ids == reference(tiny, p, n)
        assert streamed[r.id] == results[r.id].token_ids
        assert results[r.id].finish_reason == "length"
    assert eng.cache.allocated_blocks() == 0
    assert max(s.running for s in eng.history) <= 4
    assert max(s.prefill_tokens for s in eng.history) <= 7
    # Prefill and decode really did overlap: some step computed both.
    assert any(s.prefill_tokens and s.decode_tokens for s in eng.history)


def test_preemption_under_memory_pressure_keeps_outputs_exact(tiny):
    prompts, new = prompts_and_lengths(seed=1, n=5)
    need = sum(-(-(len(p) + n) // 4) for p, n in zip(prompts, new))
    eng = make_engine(tiny, num_blocks=12, block_size=4)  # far fewer blocks than `need`
    assert need > 12
    results = eng.generate(prompts, [SamplingParams(max_tokens=n, ignore_eos=True) for n in new])
    for res, p, n in zip(results, prompts, new):
        assert res.token_ids == reference(tiny, p, n)
    assert eng.scheduler.num_preemptions > 0
    assert sum(r.preemptions for r in results) == eng.scheduler.num_preemptions
    assert eng.cache.allocated_blocks() == 0


def test_abort_frees_blocks_and_reports_cancelled(tiny):
    eng = make_engine(tiny)
    results, _, make = collector()
    a = eng.add_request(list(range(10)), SamplingParams(max_tokens=50, ignore_eos=True))
    b = eng.add_request(list(range(5)), SamplingParams(max_tokens=50, ignore_eos=True))
    a.on_event, b.on_event = make(a.id), make(b.id)
    for _ in range(3):
        eng.step()
    eng.abort(a)
    eng.step()
    assert results[a.id].finish_reason == "cancelled" and len(results[a.id].token_ids) == 3
    assert a.id not in eng.cache.block_tables
    while eng.scheduler.has_work():
        eng.step()
    assert results[b.id].finish_reason == "length"
    assert eng.cache.allocated_blocks() == 0


def test_rejects_requests_that_can_never_fit(tiny):
    eng = make_engine(tiny, num_blocks=4, block_size=4)
    with pytest.raises(ValueError, match="whole pool"):
        eng.add_request(list(range(10)), SamplingParams(max_tokens=10))
    with pytest.raises(ValueError, match="max_seq_len"):
        make_engine(tiny).add_request(list(range(100)), SamplingParams(max_tokens=100))


def test_background_thread_serves_concurrent_callers(tiny):
    eng = make_engine(tiny).start()
    try:
        prompts, new = prompts_and_lengths(seed=2, n=4)
        done = {i: threading.Event() for i in range(4)}
        out = {}

        def cb(i):
            def on_event(ev):
                if isinstance(ev, GenerationResult):
                    out[i] = ev.token_ids
                    done[i].set()
            return on_event

        for i, (p, n) in enumerate(zip(prompts, new)):
            eng.add_request(p, SamplingParams(max_tokens=n, ignore_eos=True), on_event=cb(i))
        assert all(e.wait(timeout=30) for e in done.values())
        for i, (p, n) in enumerate(zip(prompts, new)):
            assert out[i] == reference(tiny, p, n)
    finally:
        eng.shutdown()


@real_model
def test_real_model_continuous_matches_one_at_a_time():
    from nanoserve.engine import Engine

    engine = Engine(MODEL, device="cpu", dtype=torch.float32, max_seq_len=1024)
    llm = LLMEngine.from_engine(engine, num_blocks=128, block_size=16,
                                scheduler_config=SchedulerConfig(max_prefill_tokens=24))
    prompts = [engine.encode_prompt(messages=[{"role": "user", "content": c}]) for c in
               ["What is 2+2? Answer with one number.", "Name a fruit.",
                "Write a haiku about GPUs, then explain it in two sentences.", "Say hello in French."]]
    p = SamplingParams(max_tokens=25)
    got = llm.generate(prompts, p)
    for prompt, g in zip(prompts, got):
        alone = engine.generate(prompt, p)
        assert g.token_ids == alone.token_ids and g.finish_reason == alone.finish_reason
        assert len(g.itl_s) == max(0, g.completion_tokens - 1)
