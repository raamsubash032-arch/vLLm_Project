"""Unit tests for the hand-written model pieces, plus an end-to-end parity test.

The parity test downloads a small model and needs `transformers`; set
NANOSERVE_TEST_MODEL to pick another, or NANOSERVE_SKIP_PARITY=1 to skip it.
"""

import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanoserve.config import ModelConfig  # noqa: E402
from nanoserve.model import Transformer, apply_rope, attention, causal_mask, RotaryEmbedding  # noqa: E402

TINY = ModelConfig(
    vocab_size=101, hidden_size=64, intermediate_size=128, num_layers=2,
    num_heads=4, num_kv_heads=2, head_dim=16, max_position_embeddings=128,
    attention_bias=True, tie_word_embeddings=True, model_type="qwen2",
)


def test_attention_matches_sdpa_with_gqa():
    torch.manual_seed(0)
    q = torch.randn(2, 4, 7, 16)
    k = torch.randn(2, 2, 7, 16)
    v = torch.randn(2, 2, 7, 16)
    ours = attention(q, k, v, causal_mask(7, "cpu"), group=2)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True)
    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)


def test_rope_preserves_norm_and_relative_position():
    rope = RotaryEmbedding(TINY)
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)

    def rot(x, pos):
        cos, sin = rope(torch.tensor([[pos]]))
        return apply_rope(x, cos, sin)

    # Rotation doesn't change length...
    torch.testing.assert_close(rot(q, 5).norm(), q.norm())
    # ...and q·k depends only on the distance between positions.
    s1 = (rot(q, 3) * rot(k, 1)).sum()
    s2 = (rot(q, 10) * rot(k, 8)).sum()
    torch.testing.assert_close(s1, s2, atol=1e-5, rtol=1e-5)


def test_causality_future_tokens_dont_change_past_logits():
    torch.manual_seed(0)
    model = Transformer(TINY).eval()
    ids = torch.randint(0, TINY.vocab_size, (1, 10))
    with torch.no_grad():
        full = model(ids)
        prefix = model(ids[:, :6])
    torch.testing.assert_close(full[:, :6], prefix, atol=1e-5, rtol=1e-5)


def test_tied_embeddings_share_storage():
    model = Transformer(TINY)
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


@pytest.mark.skipif(os.environ.get("NANOSERVE_SKIP_PARITY") == "1", reason="parity test disabled")
def test_logits_match_huggingface():
    transformers = pytest.importorskip("transformers")
    from nanoserve.loader import load_model

    name = os.environ.get("NANOSERVE_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    ours, cfg, model_dir = load_model(name, device="cpu", dtype=torch.float32)
    ref = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager").eval()
    tok = transformers.AutoTokenizer.from_pretrained(model_dir)

    ids = tok("The quick brown fox jumps over the lazy dog because", return_tensors="pt").input_ids
    with torch.inference_mode():
        a, b = ours(ids), ref(ids).logits
    assert (a - b).abs().max().item() < 1e-5
    assert torch.equal(a.argmax(-1), b.argmax(-1))
