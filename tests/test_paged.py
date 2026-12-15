"""Phase 3 tests: paged KV-cache must be invisible to the model's outputs."""

import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanoserve.model import KVCache, Transformer  # noqa: E402
from nanoserve.paged import BlockAllocator, OutOfBlocks, PagedKVCache  # noqa: E402
from test_engine import MODEL, real_model  # noqa: E402
from test_model import TINY  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return Transformer(TINY).eval()


def scrambled_cache(num_blocks=64, block_size=4, seed=0):
    """A pool whose free list is shuffled, so sequences get scattered, out-of-order blocks."""
    cache = PagedKVCache(TINY, num_blocks, block_size, "cpu", torch.float32)
    order = list(range(num_blocks))
    random.Random(seed).shuffle(order)
    cache.allocator._free.clear()
    cache.allocator._free.extend(order)
    return cache


def test_allocator_reuses_freed_blocks():
    a = BlockAllocator(3)
    got = [a.allocate() for _ in range(3)]
    with pytest.raises(OutOfBlocks):
        a.allocate()
    a.free(got[:2])
    assert a.num_free == 2 and a.allocate() in got[:2]


@torch.no_grad()
def test_paged_batch_matches_each_sequence_alone(tiny):
    """Three sequences of different lengths, prefilled together (padded), then decoded
    together, must give the same logits as running each alone without any cache."""
    torch.manual_seed(1)
    lens = [3, 9, 6]
    total = 14
    seqs = [torch.randint(0, TINY.vocab_size, (total,)) for _ in lens]
    refs = [tiny(s[None]) for s in seqs]  # [1, total, V] each

    cache = scrambled_cache()
    ids = [10, 11, 12]
    for i in ids:
        cache.add_sequence(i)

    # Padded batched prefill of different-length prompts.
    T = max(lens)
    batch = torch.zeros(3, T, dtype=torch.long)
    for b, n in enumerate(lens):
        batch[b, :n] = seqs[b][:n]
    cache.prepare(ids, lens)
    out = tiny(batch, cache=cache)
    for b, n in enumerate(lens):
        torch.testing.assert_close(out[b, :n], refs[b][0, :n], atol=1e-5, rtol=1e-5)

    # last_only picks each row's own last real token.
    cache2 = scrambled_cache(seed=1)
    for i in ids:
        cache2.add_sequence(i)
    cache2.prepare(ids, lens)
    last = tiny(batch, cache=cache2, last_only=True)
    for b, n in enumerate(lens):
        torch.testing.assert_close(last[b, 0], refs[b][0, n - 1], atol=1e-5, rtol=1e-5)

    # Batched decode, one token per sequence per step, each at its own position.
    pos = list(lens)
    while min(pos) < total:
        cache.prepare(ids, [1, 1, 1])
        step = torch.stack([seqs[b][min(pos[b], total - 1)] for b in range(3)])[:, None]
        out = tiny(step, cache=cache)
        for b in range(3):
            if pos[b] < total:
                torch.testing.assert_close(out[b, 0], refs[b][0, pos[b]], atol=1e-5, rtol=1e-5)
        pos = [p + 1 for p in pos]

    # Blocks were scattered, not contiguous: the block table is doing real work.
    t = cache.block_tables[11]
    assert t != list(range(t[0], t[0] + len(t)))


@torch.no_grad()
def test_paged_matches_contiguous_cache(tiny):
    ids = torch.randint(0, TINY.vocab_size, (1, 11))
    contig = KVCache(TINY, 1, 11, "cpu", torch.float32)
    paged = scrambled_cache(block_size=3)
    paged.add_sequence(0)

    a = [tiny(ids[:, :5], cache=contig, start_pos=0)]
    paged.prepare([0], [5])
    b = [tiny(ids[:, :5], cache=paged)]
    for t in range(5, 11):
        a.append(tiny(ids[:, t:t + 1], cache=contig, start_pos=t))
        paged.prepare([0], [1])
        b.append(tiny(ids[:, t:t + 1], cache=paged))
    torch.testing.assert_close(torch.cat(b, 1), torch.cat(a, 1), atol=1e-5, rtol=1e-5)


def test_blocks_allocated_on_demand_and_freed():
    cache = PagedKVCache(TINY, num_blocks=8, block_size=4, device="cpu", dtype=torch.float32)
    cache.add_sequence(0)
    cache.prepare([0], [5])  # 5 tokens -> 2 blocks
    assert cache.allocated_blocks() == 2 and cache.used_tokens() == 5
    for _ in range(3):
        cache.prepare([0], [1])  # 8 tokens still fit in 2 blocks
    assert cache.allocated_blocks() == 2
    cache.prepare([0], [1])  # the 9th token opens a 3rd block
    assert cache.allocated_blocks() == 3
    assert cache.utilization() == pytest.approx(9 / 12)
    cache.free_sequence(0)
    assert cache.allocated_blocks() == 0 and cache.allocator.num_free == 8


def test_out_of_blocks_allocates_nothing():
    cache = PagedKVCache(TINY, num_blocks=3, block_size=4, device="cpu", dtype=torch.float32)
    cache.add_sequence(0)
    cache.add_sequence(1)
    cache.prepare([0], [8])  # 2 blocks
    with pytest.raises(OutOfBlocks):
        cache.prepare([0, 1], [1, 4])  # needs 2 more, 1 free
    assert cache.allocator.num_free == 1 and cache.seq_lens == {0: 8, 1: 0}


# ------------------------------------------------------------------ real model


@real_model
def test_batched_generation_matches_one_at_a_time():
    from nanoserve.batch import PagedEngine
    from nanoserve.engine import Engine
    from nanoserve.sampling import SamplingParams

    engine = Engine(MODEL, device="cpu", dtype=torch.float32, max_seq_len=1024)
    paged = PagedEngine.from_engine(engine, num_blocks=64, block_size=16)
    prompts = [engine.encode_prompt(messages=[{"role": "user", "content": c}]) for c in
               ["What is 2+2? Answer with one number.", "Name a fruit.",
                "Write a haiku about GPUs, then explain it in two sentences."]]
    p = SamplingParams(max_tokens=30)
    batched = paged.generate_batch(prompts, p)
    for prompt, got in zip(prompts, batched.results):
        alone = engine.generate(prompt, p)
        assert got.token_ids == alone.token_ids
        assert got.finish_reason == alone.finish_reason
    assert paged.cache.allocated_blocks() == 0  # everything returned to the pool
    assert batched.peak_blocks <= 64
