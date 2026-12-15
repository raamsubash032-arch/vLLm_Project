"""Phase 5 tests: speculative decoding must reproduce the target model exactly."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanoserve.model import Transformer  # noqa: E402
from nanoserve.sampling import SamplingParams  # noqa: E402
from nanoserve.speculative import SpeculativeDecoder, verify_sampling  # noqa: E402
from test_continuous import reference  # noqa: E402
from test_model import TINY  # noqa: E402


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    target = Transformer(TINY).eval()
    torch.manual_seed(123)
    draft = Transformer(TINY).eval()  # different random weights: a poor but valid draft
    return target, draft


@pytest.mark.parametrize("k", [1, 2, 4, 7])
def test_greedy_speculative_equals_target_alone(models, k):
    target, draft = models
    spec = SpeculativeDecoder(target, draft, "cpu", torch.float32, k=k)
    g = torch.Generator().manual_seed(k)
    for _ in range(4):
        prompt = torch.randint(0, TINY.vocab_size, (int(torch.randint(1, 15, (1,), generator=g)),),
                               generator=g).tolist()
        n = int(torch.randint(1, 30, (1,), generator=g))
        res, stats = spec.generate(prompt, SamplingParams(max_tokens=n, ignore_eos=True))
        assert res.token_ids == reference(target, prompt, n)
        assert stats.generated == n and stats.rounds <= n


def test_perfect_draft_accepts_everything(models):
    target, _ = models
    spec = SpeculativeDecoder(target, target, "cpu", torch.float32, k=4)
    res, stats = spec.generate([1, 2, 3], SamplingParams(max_tokens=26, ignore_eos=True))
    assert stats.acceptance_rate == 1.0
    assert stats.rounds == 6  # 5 rounds x (4 drafts + 1 bonus) = 25, then 1 more
    assert res.token_ids == reference(target, [1, 2, 3], 26)


def test_rejection_sampling_reproduces_target_distribution():
    """Draw d ~ q, run the accept/resample rule, and check the output is distributed as p."""
    torch.manual_seed(0)
    V, N = 6, 40000
    p = torch.softmax(torch.randn(V) * 1.5, -1)
    q = torch.softmax(torch.randn(V) * 1.5, -1)  # a deliberately different draft distribution
    bonus = torch.softmax(torch.randn(V), -1)
    gen = torch.Generator().manual_seed(1)
    counts = torch.zeros(V)
    for _ in range(N):
        d = torch.multinomial(q, 1, generator=gen)
        a, tok = verify_sampling(torch.stack([p, bonus]), q[None], d, gen)
        counts[d.item() if a == 1 else tok] += 1  # the first emitted token
    empirical = counts / N
    assert (empirical - p).abs().max() < 0.015, (empirical, p)


def test_sampled_speculative_is_reproducible_and_valid(models):
    target, draft = models
    spec = SpeculativeDecoder(target, draft, "cpu", torch.float32, k=3)
    params = SamplingParams(max_tokens=20, temperature=0.8, top_k=20, seed=5, ignore_eos=True)
    a, _ = spec.generate([4, 5, 6], params)
    b, _ = spec.generate([4, 5, 6], params)
    assert a.token_ids == b.token_ids and len(a.token_ids) == 20


def test_stops_at_eos(models):
    target, draft = models
    ref = reference(target, [9, 8, 7], 12)
    target.cfg.eos_token_ids = [ref[5]]  # pretend the 6th greedy token is EOS
    try:
        spec = SpeculativeDecoder(target, draft, "cpu", torch.float32, k=4)
        res, _ = spec.generate([9, 8, 7], SamplingParams(max_tokens=12))
        first = ref.index(ref[5])
        assert res.finish_reason == "stop" and res.token_ids == ref[:first]
    finally:
        target.cfg.eos_token_ids = []
