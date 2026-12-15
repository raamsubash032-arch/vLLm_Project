"""Compare our hand-written model with Hugging Face transformers on the same weights.

    python scripts/check_parity.py --model Qwen/Qwen2.5-0.5B-Instruct
    python scripts/check_parity.py --model HuggingFaceTB/SmolLM2-360M --dtype bfloat16 --device mps

Reports the max absolute logit difference per prompt, top-1 agreement, and
whether greedy generations are token-for-token identical.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanoserve.loader import load_model  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "In a paged KV-cache, the key and value tensors for each sequence are stored in",
    "Once upon a time, in a land far away, there lived a dragon who loved",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--gen-tokens", type=int, default=32)
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ours, cfg, model_dir = load_model(args.model, device=args.device, dtype=dtype)
    ref = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, attn_implementation="eager").to(args.device)
    ref.eval()
    tok = AutoTokenizer.from_pretrained(model_dir)
    print(f"model={args.model} type={cfg.model_type} layers={cfg.num_layers} "
          f"heads={cfg.num_heads}/{cfg.num_kv_heads} kv  device={args.device} dtype={args.dtype}\n")

    worst = 0.0
    all_gen_match = True
    for prompt in PROMPTS:
        ids = tok(prompt, return_tensors="pt").input_ids.to(args.device)
        with torch.inference_mode():
            a = ours(ids).float()
            b = ref(ids).logits.float()
        diff = (a - b).abs().max().item()
        top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
        worst = max(worst, diff)

        with torch.inference_mode():
            g_ours = ours.generate_naive(ids, args.gen_tokens)
            # Plain greedy: override the checkpoint's generation_config (Qwen ships
            # repetition_penalty=1.1, which HF applies even with do_sample=False).
            g_ref = ref.generate(ids, max_new_tokens=args.gen_tokens, do_sample=False,
                                 repetition_penalty=1.0, top_k=None, top_p=None, temperature=None,
                                 min_new_tokens=args.gen_tokens, pad_token_id=tok.eos_token_id)
        n = min(g_ours.shape[1], g_ref.shape[1])
        match = torch.equal(g_ours[:, :n], g_ref[:, :n])
        all_gen_match &= match
        print(f"T={ids.shape[1]:3d}  max|Δlogit|={diff:.2e}  top1 agree={top1:.0%}  greedy {args.gen_tokens} tok "
              f"{'identical' if match else 'DIFFERENT'}  | {prompt[:40]!r}")

    # Batched prompts of equal length must give the same result as one at a time.
    ids = tok(PROMPTS[0], return_tensors="pt").input_ids.to(args.device).repeat(3, 1)
    with torch.inference_mode():
        batched = ours(ids).float()
    batch_ok = (batched - batched[:1]).abs().max().item()
    print(f"\nbatch-of-3 consistency: max|Δ|={batch_ok:.2e}")

    # Rough speed of the naive (no KV-cache) loop, as the Phase 2 baseline.
    ids = tok(PROMPTS[0], return_tensors="pt").input_ids.to(args.device)
    t0 = time.perf_counter()
    ours.generate_naive(ids, 64)
    if args.device == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    print(f"naive generate (no KV-cache): {64 / dt:.1f} tok/s on {args.device}")

    print(f"\nWORST max|Δlogit| = {worst:.2e}; greedy outputs identical: {all_gen_match}")


if __name__ == "__main__":
    main()
