"""Benchmark: naive generation (re-run the whole sequence) vs KV-cached generation.

    python scripts/bench_kvcache.py --device mps --dtype bfloat16
    python scripts/bench_kvcache.py --device cpu --dtype float32 --lengths 32 128

Same prompt, greedy decoding, EOS ignored so both paths generate exactly N
tokens. Also checks that both produce the same tokens. Writes results/kvcache_<device>.json.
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
from nanoserve.model import KVCache  # noqa: E402
from nanoserve.sampling import SamplingParams  # noqa: E402

PROMPT = ("You are a helpful assistant. Summarize the following text in detail.\n\n"
          + "Large language model inference has two phases: prefill, which processes the prompt in "
            "parallel, and decode, which produces one token at a time. " * 8)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def time_naive(engine: Engine, prompt: list[int], n: int) -> tuple[float, list[int]]:
    ids = torch.tensor([prompt], device=engine.device)
    sync(engine.device)
    t0 = time.perf_counter()
    out = engine.model.generate_naive(ids, n)
    sync(engine.device)
    return time.perf_counter() - t0, out[0, len(prompt):].tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--lengths", type=int, nargs="+", default=[32, 128, 256, 512])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    engine = Engine(args.model, args.device, getattr(torch, args.dtype), max_seq_len=4096)
    prompt = engine.encode_prompt(PROMPT)
    print(f"{args.model} on {args.device}/{args.dtype}, prompt = {len(prompt)} tokens\n")

    # Warm up kernels / allocator on both paths.
    engine.generate(prompt, SamplingParams(max_tokens=8, ignore_eos=True))
    time_naive(engine, prompt, 4)

    rows = []
    print(f"{'new tok':>8} | {'naive tok/s':>11} | {'cached tok/s':>12} | {'speedup':>7} | "
          f"{'TTFT ms':>7} | {'decode tok/s':>12} | same tokens")
    for n in args.lengths:
        naive_t, naive_tokens, cached = [], None, []
        for _ in range(args.repeats):
            t, naive_tokens = time_naive(engine, prompt, n)
            naive_t.append(t)
            cached.append(engine.generate(prompt, SamplingParams(max_tokens=n, ignore_eos=True)))
        naive_s = sorted(naive_t)[len(naive_t) // 2]  # median
        c = sorted(cached, key=lambda r: r.total_s)[len(cached) // 2]
        same = c.token_ids == naive_tokens
        row = {
            "new_tokens": n,
            "naive_tok_s": n / naive_s,
            "cached_tok_s": n / c.total_s,
            "speedup": naive_s / c.total_s,
            "ttft_ms": c.ttft_s * 1000,
            "decode_tok_s": c.decode_tokens_per_s,
            "identical_tokens": same,
        }
        rows.append(row)
        print(f"{n:>8} | {row['naive_tok_s']:>11.1f} | {row['cached_tok_s']:>12.1f} | {row['speedup']:>6.1f}x | "
              f"{row['ttft_ms']:>7.1f} | {row['decode_tok_s']:>12.1f} | {same}")

    bpt = KVCache.bytes_per_token(engine.cfg, engine.dtype)
    print(f"\nKV-cache cost: {bpt / 1024:.1f} KiB per token "
          f"({engine.cfg.num_layers} layers x 2 (K,V) x {engine.cfg.num_kv_heads} kv heads x "
          f"{engine.cfg.head_dim} dims). A full {engine.max_seq_len}-token reservation = "
          f"{bpt * engine.max_seq_len / 2**20:.0f} MiB per sequence.")

    out = ROOT / "results" / f"kvcache_{args.device}_{args.dtype}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "device": args.device, "dtype": args.dtype,
                               "prompt_tokens": len(prompt), "kv_bytes_per_token": bpt, "rows": rows}, indent=2))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
