"""Phase 4 benchmark: online serving with requests arriving over time.

    python scripts/bench_serving.py --device mps --dtype bfloat16 --rates 1 4 16

Requests arrive as a Poisson process at `rate` requests/second, each with its
own output length (long-tailed, 16-384 tokens; EOS ignored so every system does
exactly the same work). The same workload is served three ways, in real time:

  sequential  Phase 2 engine: one request at a time, first come first served
  static      Phase 3: when idle, take everything that has arrived (up to
              --max-batch) as a batch and run it until its longest member finishes
  continuous  Phase 4: requests join and leave the running batch every step

Reports output throughput, time-to-first-token (TTFT), time-per-output-token
(TPOT, the average gap between a request's tokens after the first) and
end-to-end latency, mean and p99. Writes results/serving_<device>_<dtype>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench_paged import STYLES, TOPICS  # noqa: E402
from nanoserve.batch import PagedEngine  # noqa: E402
from nanoserve.engine import Engine, GenerationResult  # noqa: E402
from nanoserve.llm_engine import LLMEngine  # noqa: E402
from nanoserve.sampling import SamplingParams  # noqa: E402
from nanoserve.scheduler import SchedulerConfig  # noqa: E402


def make_workload(prompts, n, rate, seed=0):
    rnd = random.Random(seed)
    t, reqs = 0.0, []
    for i in range(n):
        t += rnd.expovariate(rate)
        out_len = int(min(384, max(16, round(math.exp(rnd.gauss(math.log(96), 0.8))))))
        reqs.append({"arrival": t, "prompt": prompts[i % len(prompts)], "max_tokens": out_len})
    return reqs


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def summarize(name, records, tokens):
    """records: list of (arrival, first_token_time, finish_time, n_tokens) in absolute seconds."""
    start = min(r[0] for r in records)
    end = max(r[2] for r in records)
    ttft = [r[1] - r[0] for r in records]
    e2e = [r[2] - r[0] for r in records]
    tpot = [(r[2] - r[1]) / (r[3] - 1) for r in records if r[3] > 1]
    return {
        "system": name, "throughput_tok_s": tokens / (end - start),
        "ttft_mean_s": sum(ttft) / len(ttft), "ttft_p99_s": pct(ttft, 99),
        "tpot_mean_ms": 1000 * sum(tpot) / len(tpot), "tpot_p99_ms": 1000 * pct(tpot, 99),
        "e2e_mean_s": sum(e2e) / len(e2e), "e2e_p99_s": pct(e2e, 99),
    }


def wait_until(t_abs):
    dt = t_abs - time.perf_counter()
    if dt > 0:
        time.sleep(dt)


def run_sequential(engine: Engine, work):
    t0 = time.perf_counter()
    recs, tokens = [], 0
    for w in work:
        wait_until(t0 + w["arrival"])
        start = time.perf_counter()
        r = engine.generate(w["prompt"], SamplingParams(max_tokens=w["max_tokens"], ignore_eos=True))
        recs.append((t0 + w["arrival"], start + r.ttft_s, start + r.total_s, r.completion_tokens))
        tokens += r.completion_tokens
    return recs, tokens


def run_static(paged: PagedEngine, work, max_batch):
    t0 = time.perf_counter()
    recs, tokens, i = [], 0, 0
    while i < len(work):
        wait_until(t0 + work[i]["arrival"])
        now = time.perf_counter() - t0
        batch = [w for w in work[i:] if w["arrival"] <= now][:max_batch]
        i += len(batch)
        start = time.perf_counter()
        res = paged.generate_batch([w["prompt"] for w in batch],
                                   [SamplingParams(max_tokens=w["max_tokens"], ignore_eos=True) for w in batch])
        for w, r in zip(batch, res.results):
            recs.append((t0 + w["arrival"], start + r.ttft_s, start + r.total_s, r.completion_tokens))
            tokens += r.completion_tokens
    return recs, tokens


def run_continuous(llm: LLMEngine, work):
    t0 = time.perf_counter()
    done: dict[int, GenerationResult] = {}
    reqs, i = [], 0
    while len(done) < len(work):
        now = time.perf_counter() - t0
        while i < len(work) and work[i]["arrival"] <= now:
            w = work[i]
            r = llm.add_request(w["prompt"], SamplingParams(max_tokens=w["max_tokens"], ignore_eos=True))
            r.arrival = t0 + w["arrival"]  # count queueing from the true arrival, not from when we noticed
            r.on_event = (lambda rid: lambda ev: done.__setitem__(rid, ev)
                          if isinstance(ev, GenerationResult) else None)(r.id)
            reqs.append(r)
            i += 1
        if not llm.step() and i < len(work):
            wait_until(t0 + work[i]["arrival"])
    recs = [(r.arrival, r.first_token_time, r.arrival + done[r.id].total_s, done[r.id].completion_tokens)
            for r in reqs]
    return recs, sum(x[3] for x in recs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--rates", type=float, nargs="+", default=[1, 4, 16])
    ap.add_argument("--num-requests", type=int, default=48)
    ap.add_argument("--max-batch", type=int, default=32, help="static batching's largest batch")
    ap.add_argument("--skip-sequential", action="store_true")
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    engine = Engine(args.model, args.device, dtype, max_seq_len=2048)
    paged = PagedEngine.from_engine(engine, kv_budget_bytes=1 << 30)
    llm = LLMEngine.from_engine(engine, kv_budget_bytes=1 << 30,
                                scheduler_config=SchedulerConfig(max_num_seqs=64, max_prefill_tokens=512))
    prompts = [engine.encode_prompt(messages=[{"role": "user", "content": f"Explain {t} {s}."}])
               for s in STYLES for t in TOPICS]

    warm = SamplingParams(max_tokens=8, ignore_eos=True)
    engine.generate(prompts[0], warm)
    paged.generate_batch(prompts[:8], warm)
    llm.generate(prompts[:8], warm)

    all_rows = []
    for rate in args.rates:
        work = make_workload(prompts, args.num_requests, rate)
        total = sum(w["max_tokens"] for w in work)
        print(f"\nrate {rate:g} req/s, {len(work)} requests, {total} output tokens "
              f"(per request {min(w['max_tokens'] for w in work)}-{max(w['max_tokens'] for w in work)})")
        print(f"  {'system':<11} {'tok/s':>7} | {'TTFT mean':>9} {'p99':>7} | {'TPOT mean':>9} {'p99':>7} | "
              f"{'latency mean':>12} {'p99':>7}")
        systems = [("static", lambda: run_static(paged, work, args.max_batch)),
                   ("continuous", lambda: run_continuous(llm, work))]
        if not args.skip_sequential:
            systems.insert(0, ("sequential", lambda: run_sequential(engine, work)))
        for name, fn in systems:
            recs, tokens = fn()
            assert tokens == total, (name, tokens, total)
            s = summarize(name, recs, tokens)
            s["rate"] = rate
            all_rows.append(s)
            print(f"  {name:<11} {s['throughput_tok_s']:7.1f} | {s['ttft_mean_s']:8.2f}s {s['ttft_p99_s']:6.2f}s | "
                  f"{s['tpot_mean_ms']:7.1f}ms {s['tpot_p99_ms']:5.1f}ms | {s['e2e_mean_s']:11.2f}s "
                  f"{s['e2e_p99_s']:6.2f}s")
        print(f"  continuous: {llm.scheduler.num_preemptions} preemptions so far, "
              f"peak running batch {max(h.running for h in llm.history)}")

    out = ROOT / "results" / f"serving_{args.device}_{args.dtype}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "device": args.device, "dtype": args.dtype,
                               "num_requests": args.num_requests, "rows": all_rows}, indent=2))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
