"""Phase 2 tests: KV-cache correctness, sampling, streaming text, the HTTP server.

Tests marked `real_model` load Qwen2.5-0.5B on CPU (set NANOSERVE_SKIP_PARITY=1 to skip).
"""

import json
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanoserve.model import KVCache, Transformer, causal_mask  # noqa: E402
from nanoserve.sampling import SamplingParams, sample  # noqa: E402
from test_model import TINY  # noqa: E402

real_model = pytest.mark.skipif(os.environ.get("NANOSERVE_SKIP_PARITY") == "1", reason="real model disabled")
MODEL = os.environ.get("NANOSERVE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return Transformer(TINY).eval()


def test_causal_mask_with_offset():
    m = causal_mask(2, "cpu", start_pos=3)[0, 0]  # queries at positions 3, 4 over keys 0..4
    assert torch.isfinite(m[0]).tolist() == [True, True, True, True, False]
    assert torch.isfinite(m[1]).tolist() == [True] * 5


@torch.no_grad()
def test_cached_decoding_matches_full_forward(tiny):
    ids = torch.randint(0, TINY.vocab_size, (2, 12))
    full = tiny(ids)

    cache = KVCache(TINY, batch_size=2, max_len=12, device="cpu", dtype=torch.float32)
    # Prefill 5 tokens, then a chunk of 3, then one token at a time.
    pieces = [tiny(ids[:, :5], cache=cache, start_pos=0), tiny(ids[:, 5:8], cache=cache, start_pos=5)]
    for t in range(8, 12):
        pieces.append(tiny(ids[:, t:t + 1], cache=cache, start_pos=t))
    stepped = torch.cat(pieces, dim=1)

    torch.testing.assert_close(stepped, full, atol=1e-5, rtol=1e-5)
    assert cache.length == 12


@torch.no_grad()
def test_last_only_returns_final_position(tiny):
    ids = torch.randint(0, TINY.vocab_size, (1, 7))
    torch.testing.assert_close(tiny(ids, last_only=True), tiny(ids)[:, -1:])


def test_cache_overflow_raises(tiny):
    cache = KVCache(TINY, 1, 4, "cpu", torch.float32)
    with pytest.raises(ValueError, match="overflow"):
        tiny(torch.zeros(1, 5, dtype=torch.long), cache=cache)


def test_kv_bytes_per_token():
    # 2 (K and V) * 2 layers * 2 kv heads * 16 dims * 2 bytes (bf16)
    assert KVCache.bytes_per_token(TINY, torch.bfloat16) == 256


def test_sampling_filters():
    torch.manual_seed(0)
    logits = torch.randn(4, 50)
    greedy = logits.argmax(-1)
    assert torch.equal(sample(logits, SamplingParams(temperature=0)), greedy)
    assert torch.equal(sample(logits, SamplingParams(temperature=1.0, top_k=1)), greedy)
    assert torch.equal(sample(logits, SamplingParams(temperature=1.0, top_p=1e-6)), greedy)

    p = SamplingParams(temperature=0.8, top_k=10, top_p=0.9)
    a = sample(logits, p, torch.Generator().manual_seed(7))
    b = sample(logits, p, torch.Generator().manual_seed(7))
    assert torch.equal(a, b)
    top10 = logits.topk(10, -1).indices
    assert all(a[i] in top10[i] for i in range(4))


# ------------------------------------------------------------------ real model


@pytest.fixture(scope="module")
def engine():
    from nanoserve.engine import Engine

    return Engine(MODEL, device="cpu", dtype=torch.float32, max_seq_len=1024)


@real_model
def test_engine_greedy_matches_naive_generation(engine):
    prompt = engine.encode_prompt("The three primary colors are")
    r = engine.generate(prompt, SamplingParams(max_tokens=24, ignore_eos=True))
    naive = engine.model.generate_naive(torch.tensor([prompt]), 24)[0, len(prompt):].tolist()
    assert r.token_ids == naive
    assert r.finish_reason == "length" and r.completion_tokens == 24
    assert 0 < r.ttft_s <= r.total_s


@real_model
def test_streamed_text_equals_final_text(engine):
    from nanoserve.engine import GenerationResult, StreamEvent

    msgs = [{"role": "user", "content": "Reply with three emoji and the word 日本語, nothing else."}]
    events = list(engine.generate_stream(engine.encode_prompt(messages=msgs), SamplingParams(max_tokens=40)))
    streamed = "".join(e.text for e in events if isinstance(e, StreamEvent))
    final = events[-1]
    assert isinstance(final, GenerationResult)
    assert streamed == final.text
    assert "�" not in streamed
    assert final.finish_reason == "stop"  # chat model ends its turn with <|im_end|>


@real_model
def test_chat_template_is_chatml(engine):
    text = engine.tokenizer.apply_chat_template([{"role": "user", "content": "hi"}])
    assert "<|im_start|>user\nhi<|im_end|>" in text
    assert text.endswith("<|im_start|>assistant\n")


@real_model
def test_server_streams_sse(engine):
    from fastapi.testclient import TestClient

    from nanoserve.llm_engine import LLMEngine
    from nanoserve.server import create_app

    llm = LLMEngine.from_engine(engine, num_blocks=64).start()
    client = TestClient(create_app(llm))
    assert client.get("/health").json()["status"] == "ok"

    body = {"prompt": "1, 2, 3, 4,", "max_tokens": 8}
    with client.stream("POST", "/generate", json=body) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        lines = [ln[len("data: "):] for ln in resp.iter_lines() if ln.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    done = json.loads(lines[-2])
    assert done["done"] and done["usage"]["completion_tokens"] == 8
    text = "".join(json.loads(x)["text"] for x in lines[:-2])

    nonstream = client.post("/generate", json={**body, "stream": False}).json()
    assert nonstream["text"] == text  # greedy: same answer either way

    assert client.post("/generate", json={"max_tokens": 5}).status_code == 422  # no prompt
    assert client.post("/generate", json={"prompt": "x", "max_tokens": 5000}).status_code == 400

    # Several clients at once share the batch and still get exactly their own answer.
    from concurrent.futures import ThreadPoolExecutor
    bodies = [{"prompt": f"{i} + {i} =", "max_tokens": 6, "stream": False} for i in range(1, 6)]
    with ThreadPoolExecutor(5) as pool:
        concurrent = list(pool.map(lambda b: client.post("/generate", json=b).json()["text"], bodies))
    alone = [engine.generate(engine.encode_prompt(b["prompt"]), SamplingParams(max_tokens=6)).text for b in bodies]
    assert concurrent == alone
    stats = client.get("/stats").json()
    assert stats["running"] == 0 and stats["kv_blocks_used"] == 0 and stats["tokens_generated"] > 0
    llm.shutdown()


@real_model
def test_cancel_stops_generation_and_frees_engine(engine):
    import threading

    from nanoserve.engine import GenerationResult

    cancel = threading.Event()
    prompt = engine.encode_prompt("Count from one to one hundred:")
    n_tokens = 0
    for ev in engine.generate_stream(prompt, SamplingParams(max_tokens=200, ignore_eos=True), cancel):
        if isinstance(ev, GenerationResult):
            result = ev
        else:
            n_tokens += 1
            if n_tokens == 3:
                cancel.set()  # what the server does when the client disconnects
    assert result.finish_reason == "cancelled" and result.completion_tokens == 3
    assert engine._lock.acquire(blocking=False)  # lock was released
    engine._lock.release()

    cancel_before = threading.Event()
    cancel_before.set()
    r = list(engine.generate_stream(prompt, SamplingParams(max_tokens=5), cancel_before))
    assert len(r) == 1 and r[0].finish_reason == "cancelled"
