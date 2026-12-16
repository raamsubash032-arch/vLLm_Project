"""Phase 6 benchmark: nanoserve vs Hugging Face vs vLLM, same GPU, model and workload.

    python scripts/bench_compare.py --device cuda --dtype float16 \\
        --vllm-python /content/vllm-env/bin/python

Systems:
  hf-sequential  transformers `generate`, one request at a time (the naive baseline)
  hf-static      transformers `generate` on padded batches of whatever has arrived
                 (up to --hf-batch), each batch running until its longest request is done
  nanoserve      this engine's OpenAI-compatible server (continuous batching, paged KV)
  vllm           vLLM's OpenAI-compatible server (skipped if --vllm-python isn't given)

Both servers are driven over HTTP by the same streaming client; the Hugging Face
baselines run in-process (no HTTP cost, which only flatters them). Every request
is greedy with `ignore_eos`, so every system generates exactly the same number of
tokens. Two scenarios:

  offline  all requests arrive at once: maximum throughput
  online   Poisson arrivals at --rate requests/s: latency under load (TTFT, p99)

hf-sequential runs only offline and only on --hf-seq-requests requests: at any
real load it would take hours, and its throughput doesn't depend on the arrival
pattern anyway. HF can't stream a batched `generate`, so its time-to-first-token
is taken when the first decode step finishes (a generous lower bound).

Writes results/compare_<gpu>_<model>_<dtype>.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_paged import STYLES, TOPICS  # noqa: E402
from bench_serving import summarize  # noqa: E402


# ------------------------------------------------------------------ workload


def make_workload(n: int, rate: float | None, seed: int = 0, median_out: int = 128, max_out: int = 512):
    """n chat requests. rate=None means all arrive at t=0."""
    rnd = random.Random(seed)
    t, work = 0.0, []
    for i in range(n):
        if rate:
            t += rnd.expovariate(rate)
        out = int(min(max_out, max(16, round(math.exp(rnd.gauss(math.log(median_out), 0.7))))))
        msg = f"Explain {TOPICS[i % len(TOPICS)]} {STYLES[(i // len(TOPICS)) % len(STYLES)]}."
        work.append({"arrival": t, "messages": [{"role": "user", "content": msg}], "max_tokens": out})
    return work


# ------------------------------------------------------------------ HTTP servers


async def run_http(base_url: str, model: str, work: list[dict]) -> list[tuple]:
    """Fire each request at its arrival time; record (arrival, first token, finish, n tokens)."""
    import httpx

    limits = httpx.Limits(max_connections=2000, max_keepalive_connections=2000)
    async with httpx.AsyncClient(timeout=httpx.Timeout(None), limits=limits) as client:
        t0 = time.perf_counter() + 0.5

        async def one(w):
            arrival = t0 + w["arrival"]
            await asyncio.sleep(max(0.0, arrival - time.perf_counter()))
            body = {"model": model, "messages": w["messages"], "max_tokens": w["max_tokens"],
                    "temperature": 0, "ignore_eos": True, "stream": True,
                    "stream_options": {"include_usage": True}}
            first, n = None, None
            async with client.stream("POST", f"{base_url}/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}: {(await r.aread())[:300]!r}")
                async for line in r.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    obj = json.loads(data)
                    if obj.get("usage"):
                        n = obj["usage"]["completion_tokens"]
                    ch = obj.get("choices") or []
                    if first is None and ch and ch[0].get("delta", {}).get("content"):
                        first = time.perf_counter()
            end = time.perf_counter()
            return (arrival, first or end, end, n if n is not None else w["max_tokens"])

        return await asyncio.gather(*(one(w) for w in work))


class Server:
    """Start an OpenAI-compatible server as a subprocess, wait for it, stop it afterwards."""

    def __init__(self, name: str, cmd: list[str], port: int, log_dir: Path, ready_timeout: float):
        self.name, self.cmd, self.port = name, cmd, port
        self.log = log_dir / f"{name}.log"
        self.ready_timeout = ready_timeout

    def __enter__(self):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.log, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self.fh, stderr=subprocess.STDOUT)
        deadline = time.time() + self.ready_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} exited early; see {self.log}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=2)
                return self
            except Exception:
                time.sleep(2)
        raise TimeoutError(f"{self.name} not ready after {self.ready_timeout:.0f}s; see {self.log}")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.fh.close()


# ------------------------------------------------------------------ Hugging Face baselines


class HFRunner:
    def __init__(self, model_name: str, device: str, dtype):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
        self.device = device

    def _sync(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        elif self.device == "mps":
            self.torch.mps.synchronize()

    def _generate(self, work: list[dict]) -> tuple[float, float]:
        """Run one padded batch. Returns (time of first decoded token, end time)."""
        from transformers import LogitsProcessor, LogitsProcessorList

        texts = [self.tok.apply_chat_template(w["messages"], tokenize=False, add_generation_prompt=True)
                 for w in work]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
        n = max(w["max_tokens"] for w in work)
        stamps = []

        class Stamp(LogitsProcessor):  # called once per decode step, after that step's forward pass
            def __call__(self, input_ids, scores):
                stamps.append(time.perf_counter())
                return scores

        with self.torch.inference_mode():
            self.model.generate(**enc, max_new_tokens=n, min_new_tokens=n, do_sample=False,
                                repetition_penalty=1.0, top_k=None, top_p=None, temperature=None,
                                pad_token_id=self.tok.pad_token_id, logits_processor=LogitsProcessorList([Stamp()]))
        self._sync()
        return stamps[0], time.perf_counter()

    def warmup(self, work):
        self._generate(work[:2])

    def run_sequential(self, work) -> list[tuple]:
        t0 = time.perf_counter()
        recs = []
        for w in work:
            arrival = t0 + w["arrival"]
            time.sleep(max(0.0, arrival - time.perf_counter()))
            first, end = self._generate([w])
            recs.append((arrival, first, end, w["max_tokens"]))
        return recs

    def run_static(self, work, max_batch: int) -> list[tuple]:
        t0 = time.perf_counter()
        recs, i = [], 0
        while i < len(work):
            time.sleep(max(0.0, t0 + work[i]["arrival"] - time.perf_counter()))
            now = time.perf_counter() - t0
            batch = [w for w in work[i:] if w["arrival"] <= now][:max_batch]
            i += len(batch)
            first, end = self._generate(batch)
            # Not streamed: every request in the batch is delivered when the batch ends.
            recs += [(t0 + w["arrival"], first, end, w["max_tokens"]) for w in batch]
        return recs


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--num-requests", type=int, default=200)
    ap.add_argument("--rate", type=float, default=8.0, help="online scenario arrival rate (req/s)")
    ap.add_argument("--hf-batch", type=int, default=32)
    ap.add_argument("--hf-seq-requests", type=int, default=16)
    ap.add_argument("--systems", nargs="+", default=["hf-sequential", "hf-static", "nanoserve", "vllm"])
    ap.add_argument("--vllm-python", default=None, help="python of a separate env with vllm installed")
    ap.add_argument("--kv-memory-gib", type=float, default=4.0)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6, help="vLLM's memory share")
    args = ap.parse_args()

    import torch

    gpu = torch.cuda.get_device_name() if args.device == "cuda" else args.device
    scenarios = {"offline": make_workload(args.num_requests, None),
                 "online": make_workload(args.num_requests, args.rate, seed=1)}
    total = {k: sum(w["max_tokens"] for w in v) for k, v in scenarios.items()}
    print(f"{args.model} on {gpu} ({args.dtype}); {args.num_requests} requests per scenario, "
          f"output 16-512 tokens (median 128), greedy, ignore_eos; online rate {args.rate:g} req/s\n")
    rows = []

    def record(system, scenario, recs, note=""):
        s = summarize(system, recs, sum(r[3] for r in recs))
        s.update({"scenario": scenario, "requests": len(recs), "note": note})
        rows.append(s)
        print(f"  {scenario:<8} {system:<14} {s['throughput_tok_s']:8.1f} tok/s | TTFT mean {s['ttft_mean_s']:6.2f}s "
              f"p99 {s['ttft_p99_s']:6.2f}s | latency mean {s['e2e_mean_s']:6.2f}s p99 {s['e2e_p99_s']:6.2f}s"
              + (f"  ({note})" if note else ""), flush=True)

    # Hugging Face first, in this process; freed before the servers start.
    if {"hf-sequential", "hf-static"} & set(args.systems):
        hf = HFRunner(args.model, args.device, getattr(torch, args.dtype))
        hf.warmup(scenarios["offline"])
        if "hf-sequential" in args.systems:
            sub = scenarios["offline"][: args.hf_seq_requests]
            record("hf-sequential", "offline", hf.run_sequential(sub), f"first {len(sub)} requests only")
        if "hf-static" in args.systems:
            for name, work in scenarios.items():
                record("hf-static", name, hf.run_static(work, args.hf_batch), f"batch <= {args.hf_batch}")
        del hf
        if args.device == "cuda":
            torch.cuda.empty_cache()

    log_dir = ROOT / "logs"
    servers = []
    if "nanoserve" in args.systems:
        servers.append(Server("nanoserve", [
            sys.executable, "-m", "nanoserve.server", "--model", args.model, "--device", args.device,
            "--dtype", args.dtype, "--port", "8100", "--max-seq-len", "2048", "--served-model-name", "bench",
            "--kv-memory-gib", str(args.kv_memory_gib), "--max-num-seqs", str(args.max_num_seqs),
        ] + (["--triton"] if args.device == "cuda" else []), 8100, log_dir, ready_timeout=600))
    if "vllm" in args.systems:
        if not args.vllm_python or not Path(args.vllm_python).exists():
            print("  vllm: skipped (pass --vllm-python pointing at an env with vllm installed)")
        else:
            servers.append(Server("vllm", [
                args.vllm_python, "-m", "vllm.entrypoints.openai.api_server", "--model", args.model,
                "--dtype", args.dtype, "--port", "8101", "--max-model-len", "2048",
                "--served-model-name", "bench", "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                "--max-num-seqs", str(args.max_num_seqs),
            ], 8101, log_dir, ready_timeout=900))

    for srv in servers:
        try:
            with srv:
                url = f"http://127.0.0.1:{srv.port}"
                asyncio.run(run_http(url, "bench", make_workload(8, None, seed=99)))  # warm-up
                for name, work in scenarios.items():
                    record(srv.name, name, asyncio.run(run_http(url, "bench", work)))
        except Exception as e:  # one system failing shouldn't lose the others' results
            print(f"  {srv.name}: FAILED: {e}")
            rows.append({"system": srv.name, "error": str(e)})

    # Headline ratios, computed from the rows above.
    def get(system, scenario):
        return next((r for r in rows if r.get("system") == system and r.get("scenario") == scenario), None)

    print("\nOffline throughput relative to nanoserve:")
    ns = get("nanoserve", "offline")
    if ns:
        for system in ("hf-sequential", "hf-static", "vllm"):
            r = get(system, "offline")
            if r:
                print(f"  nanoserve / {system:<14} = {ns['throughput_tok_s'] / r['throughput_tok_s']:.2f}x")

    tag = f"{gpu}_{args.model.split('/')[-1]}_{args.dtype}".replace(" ", "_")
    out = ROOT / "results" / f"compare_{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "gpu": gpu, "dtype": args.dtype, "rate": args.rate,
                               "num_requests": args.num_requests, "total_tokens": total, "rows": rows}, indent=2))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
