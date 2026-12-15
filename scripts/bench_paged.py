"""Phase 3 benchmark: KV memory waste, and what batching on a paged cache buys.

    python scripts/bench_paged.py --device mps --dtype bfloat16

Part A (accounting, no GPU work): a synthetic workload of requests with
long-tailed prompt and output lengths. For every decode step of every request,
compare tokens actually stored with slots reserved under three policies:

  * contiguous, max_seq_len per sequence  (a static cache sized for the worst case)
  * contiguous, prompt + max_tokens       (Phase 2: reserve what the request *might* use)
  * paged, block_size tokens per block     (Phase 3: reserve one block at a time)

Part B (real model): the same prompts generated one at a time (Phase 2 engine)
vs in batches on the paged cache, reporting aggregate tokens/s.

Writes results/paged_<device>_<dtype>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nanoserve.batch import PagedEngine  # noqa: E402
from nanoserve.engine import Engine  # noqa: E402
from nanoserve.model import KVCache  # noqa: E402
from nanoserve.sampling import SamplingParams  # noqa: E402

TOPICS = ["photosynthesis", "binary search", "the French Revolution", "black holes", "TCP handshakes",
          "compound interest", "the immune system", "garbage collection", "plate tectonics", "RSA encryption",
          "supply and demand", "transformers in ML", "the water cycle", "hash tables", "jazz", "vaccines"]
STYLES = ["in one sentence", "to a five-year-old", "in three bullet points", "with an analogy"]


def memory_waste(n: int, max_seq_len: int, max_tokens: int, block_sizes: list[int], seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    # Long-tailed lengths (log-normal), like real chat traffic: most short, some long.
    prompt = torch.exp(torch.randn(n, generator=g) * 0.9 + math.log(150)).clamp(8, 2048).round()
    output = torch.exp(torch.randn(n, generator=g) * 0.9 + math.log(200)).clamp(1, max_tokens).round()

    used = reserved_max = reserved_req = 0
    reserved_paged = {bs: 0 for bs in block_sizes}
    for p, o in zip(prompt.tolist(), output.tolist()):
        # Sum over every decode step k = 1..o: tokens stored are p + k.
        k = torch.arange(1, int(o) + 1)
        stored = p + k
        used += stored.sum().item()
        reserved_max += max_seq_len * o
        reserved_req += (p + max_tokens) * o
        for bs in block_sizes:
            reserved_paged[bs] += (torch.ceil(stored / bs) * bs).sum().item()

    def waste(r):
        return 1 - used / r

    return {
        "requests": n,
        "prompt_tokens_median": prompt.median().item(), "prompt_tokens_p99": prompt.quantile(0.99).item(),
        "output_tokens_median": output.median().item(), "output_tokens_p99": output.quantile(0.99).item(),
        "max_seq_len": max_seq_len, "max_tokens": max_tokens,
        "waste_contiguous_max_seq_len": waste(reserved_max),
        "waste_contiguous_prompt_plus_max_tokens": waste(reserved_req),
        "waste_paged": {bs: waste(r) for bs, r in reserved_paged.items()},
    }


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--num-prompts", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()

    # ---------------------------------------------------------------- A: memory accounting
    mw = memory_waste(2000, max_seq_len=4096, max_tokens=1024, block_sizes=[8, 16, 32])
    print("A) KV memory reserved but unused, averaged over every decode step "
          f"({mw['requests']} synthetic requests; prompt median {mw['prompt_tokens_median']:.0f}, "
          f"output median {mw['output_tokens_median']:.0f} tokens):")
    print(f"   contiguous, reserve max_seq_len={mw['max_seq_len']}: {mw['waste_contiguous_max_seq_len']:6.1%} wasted")
    print(f"   contiguous, reserve prompt+max_tokens({mw['max_tokens']}): "
          f"{mw['waste_contiguous_prompt_plus_max_tokens']:6.1%} wasted")
    for bs, w in mw["waste_paged"].items():
        print(f"   paged, block_size={bs:<2}: {w:6.1%} wasted")

    # ---------------------------------------------------------------- B: real throughput
    dtype = getattr(torch, args.dtype)
    engine = Engine(args.model, args.device, dtype, max_seq_len=2048)
    paged = PagedEngine.from_engine(engine, kv_budget_bytes=1 << 30, block_size=args.block_size)
    prompts = [engine.encode_prompt(messages=[{"role": "user", "content": f"Explain {t} {s}."}])
               for s in STYLES for t in TOPICS][: args.num_prompts]
    fixed = SamplingParams(max_tokens=args.max_tokens, ignore_eos=True)  # equal work for every config
    print(f"\nB) {len(prompts)} chat prompts x {args.max_tokens} new tokens on {args.device}/{args.dtype}, "
          f"KV pool {paged.cache.num_blocks} blocks x {args.block_size} tokens (1 GiB)")

    engine.generate(prompts[0], SamplingParams(max_tokens=8))  # warm-up
    paged.generate_batch(prompts[:4], SamplingParams(max_tokens=8))

    rows = []
    sync(engine.device)
    t0 = time.perf_counter()
    tokens = sum(engine.generate(p, fixed).completion_tokens for p in prompts)
    sync(engine.device)
    base = tokens / (time.perf_counter() - t0)
    rows.append({"config": "Phase 2, one at a time", "batch_size": 1, "tok_s": base})
    print(f"   {'Phase 2 engine, one at a time':<32} {base:8.1f} tok/s   1.0x")

    for bs in args.batch_sizes:
        sync(engine.device)
        t0 = time.perf_counter()
        tokens, peak_util = 0, []
        for i in range(0, len(prompts), bs):
            r = paged.generate_batch(prompts[i:i + bs], fixed)
            tokens += r.generated_tokens
            peak_util.append(r.peak_utilization)
        sync(engine.device)
        tps = tokens / (time.perf_counter() - t0)
        rows.append({"config": f"paged, batch {bs}", "batch_size": bs, "tok_s": tps,
                     "speedup": tps / base, "min_block_utilization": min(peak_util)})
        print(f"   {'paged, batch of ' + str(bs):<32} {tps:8.1f} tok/s {tps / base:5.1f}x   "
              f"(block utilization >= {min(peak_util):.0%})")

    # Natural stopping: sequences end at different times and give their blocks back.
    r = paged.generate_batch(prompts, SamplingParams(max_tokens=args.max_tokens))
    lens = sorted(x.completion_tokens for x in r.results)
    contiguous_reserved = sum(len(p) + args.max_tokens for p in prompts)
    print(f"\n   natural stopping, batch of {len(prompts)}: outputs {lens[0]}-{lens[-1]} tokens "
          f"(median {lens[len(lens) // 2]}); {r.generated_tokens / r.total_s:.1f} tok/s")
    print(f"   peak KV: paged {r.peak_blocks * args.block_size} slots for {r.peak_tokens} tokens "
          f"({r.peak_utilization:.0%} used) vs {contiguous_reserved} slots a contiguous cache would reserve "
          f"({r.peak_tokens / contiguous_reserved:.0%} used)")
    bpt = KVCache.bytes_per_token(engine.cfg, dtype)
    print(f"   1 GiB of KV at {bpt // 1024} KiB/token holds {(1 << 30) // bpt:,} tokens")

    out = ROOT / "results" / f"paged_{args.device}_{args.dtype}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "model": args.model, "device": args.device, "dtype": args.dtype, "block_size": args.block_size,
        "memory_waste": mw, "throughput": rows,
        "natural_stop": {"batch": len(prompts), "output_lengths": lens, "tok_s": r.generated_tokens / r.total_s,
                         "peak_blocks": r.peak_blocks, "peak_tokens": r.peak_tokens,
                         "contiguous_reserved_slots": contiguous_reserved, "timeline": r.timeline},
    }, indent=2))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
