"""Phase 5 benchmark: speculative decoding (Qwen2.5-0.5B drafts for Qwen2.5-1.5B).

    python scripts/bench_speculative.py --device mps --dtype bfloat16

Greedy decoding of chat prompts, batch size 1. For each draft length k, reports
tokens/s against the target model alone, the draft acceptance rate, tokens per
target forward pass, and whether the output is identical to the target alone.
In bf16, "identical" can fall short of 8/8: verifying k+1 tokens in one pass
rounds differently from decoding one at a time, and that flips exact near-ties
(we measured top-2 logit gaps of 0 to 0.125 at every divergence). In float32
all outputs match. Writes results/speculative_<device>_<dtype>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nanoserve.engine import Engine  # noqa: E402
from nanoserve.loader import load_model  # noqa: E402
from nanoserve.sampling import SamplingParams  # noqa: E402
from nanoserve.speculative import SpeculativeDecoder, SpecStats  # noqa: E402

PROMPTS = [
    "Explain how a hash table works.",
    "Write a Python function that checks whether a string is a palindrome, with a docstring.",
    "List the planets of the solar system in order, with one fact about each.",
    "What causes the seasons on Earth?",
    "Summarize the plot of Romeo and Juliet in a paragraph.",
    "Explain the difference between TCP and UDP.",
    "Give me a recipe for pancakes.",
    "What is gradient descent? Explain it simply.",
]


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def per_token_ms(engine_like_model, cfg, device, dtype, n=64):
    """Steady-state decode latency of one model alone, for the cost ratio c = draft/target."""
    from nanoserve.model import KVCache
    cache = KVCache(cfg, 1, n + 8, device, dtype)
    engine_like_model(torch.tensor([[1, 2, 3, 4]], device=device), cache=cache, start_pos=0)
    tok = torch.tensor([[5]], device=device)
    sync(device)
    t0 = time.perf_counter()
    for i in range(n):
        engine_like_model(tok, cache=cache, start_pos=4 + i)[:, -1].argmax().item()
    sync(device)
    return (time.perf_counter() - t0) / n * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4, 6])
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()
    dtype, dev = getattr(torch, args.dtype), torch.device(args.device)

    engine = Engine(args.target, dev, dtype, max_seq_len=2048)
    draft, dcfg, _ = load_model(args.draft, device=dev, dtype=dtype, max_positions=2048)
    spec = SpeculativeDecoder(engine.model, draft, dev, dtype, tokenizer=engine.tokenizer)
    prompts = [engine.encode_prompt(messages=[{"role": "user", "content": p}]) for p in PROMPTS]
    params = SamplingParams(max_tokens=args.max_tokens)

    engine.generate(prompts[0], SamplingParams(max_tokens=8))  # warm-up
    spec.generate(prompts[0], SamplingParams(max_tokens=8), k=2)
    per_token_ms(engine.model, engine.cfg, dev, dtype, n=8)
    per_token_ms(draft, dcfg, dev, dtype, n=8)

    t_ms = per_token_ms(engine.model, engine.cfg, dev, dtype)
    d_ms = per_token_ms(draft, dcfg, dev, dtype)
    print(f"target {args.target}: {t_ms:.1f} ms/token alone; draft {args.draft}: {d_ms:.1f} ms/token "
          f"(cost ratio c = {d_ms / t_ms:.2f})\n")

    sync(dev)
    t0 = time.perf_counter()
    base = [engine.generate(p, params) for p in prompts]
    sync(dev)
    base_s = time.perf_counter() - t0
    base_tokens = sum(r.completion_tokens for r in base)
    base_tps = base_tokens / base_s
    print(f"{'config':<14} {'tok/s':>7} {'speedup':>8} {'accept':>7} {'tok/pass':>9} identical")
    print(f"{'target alone':<14} {base_tps:7.1f} {1:7.2f}x {'':>7} {1:9.2f} -")
    rows = [{"config": "target alone", "tok_s": base_tps, "speedup": 1.0}]

    for k in args.ks:
        sync(dev)
        t0 = time.perf_counter()
        agg = SpecStats()
        same = 0
        tokens = 0
        for p, b in zip(prompts, base):
            r, st = spec.generate(p, params, k=k)
            for f in ("rounds", "drafted", "accepted", "generated"):
                setattr(agg, f, getattr(agg, f) + getattr(st, f))
            same += r.token_ids == b.token_ids
            tokens += r.completion_tokens
        sync(dev)
        tps = tokens / (time.perf_counter() - t0)
        row = {"config": f"spec k={k}", "k": k, "tok_s": tps, "speedup": tps / base_tps,
               "acceptance_rate": agg.acceptance_rate, "tokens_per_target_pass": agg.tokens_per_round,
               "identical_outputs": f"{same}/{len(prompts)}"}
        rows.append(row)
        print(f"{'spec k=' + str(k):<14} {tps:7.1f} {tps / base_tps:7.2f}x {agg.acceptance_rate:6.0%} "
              f"{agg.tokens_per_round:9.2f} {same}/{len(prompts)}")

    out = ROOT / "results" / f"speculative_{args.device}_{args.dtype}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"target": args.target, "draft": args.draft, "device": args.device,
                               "dtype": args.dtype, "target_ms_per_token": t_ms, "draft_ms_per_token": d_ms,
                               "rows": rows}, indent=2))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
