"""Phase 5 eval: does weight-only quantization hurt quality? What does it save?

    python scripts/eval_quant.py --device mps --dtype bfloat16

For each config in scripts/quant_configs.py (bf16 baseline, INT8 per-channel,
round-to-nearest INT4 variants, GPTQ INT4 variants), or the --configs subset:

* weight memory (decoder layers quantized; embedding / lm_head kept in bf16);
* WikiText-2 (test) perplexity over the first --eval-tokens tokens, in
  non-overlapping windows of --window tokens;
* agreement with the bf16 model on the same text: how often its top-1 next
  token matches, and the mean KL divergence KL(bf16 || quantized);
* greedy decode speed at batch size 1.

Writes results/quant_<model>_<device>_<dtype>.json, merging into an existing
file measured the same way.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nanoserve.loader import load_model  # noqa: E402
from nanoserve.model import KVCache  # noqa: E402
from nanoserve.quantize import model_bytes  # noqa: E402
from nanoserve.tokenizer import Tokenizer  # noqa: E402
from quant_configs import build, select, write_merged  # noqa: E402


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def decode_tok_s(model, cfg, dev, dtype, n=64):
    cache = KVCache(cfg, 1, n + 16, dev, dtype)
    logits = model(torch.arange(10, 18, device=dev)[None], cache=cache, start_pos=0, last_only=True)
    tok = logits[:, -1].argmax(-1, keepdim=True)
    sync(dev)
    t0 = time.perf_counter()
    for i in range(n):
        tok = model(tok, cache=cache, start_pos=8 + i)[:, -1].argmax(-1, keepdim=True)
        tok.item()
    sync(dev)
    return n / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--eval-tokens", type=int, default=65536)
    ap.add_argument("--configs", nargs="*", default=None, help="subset to run (bf16 always runs)")
    args = ap.parse_args()
    dev, dtype = torch.device(args.device), getattr(torch, args.dtype)

    base, cfg, model_dir = load_model(args.model, device=dev, dtype=dtype, max_positions=args.window + 64)
    import pyarrow.parquet as pq
    text = "\n\n".join(pq.read_table(ROOT / "data/wikitext-2-raw-v1/test-00000-of-00001.parquet")
                       .column("text").to_pylist())
    tok = Tokenizer(model_dir)
    ids = torch.tensor(tok.encode(text, add_special_tokens=False))
    n_windows = min(args.eval_tokens, len(ids)) // args.window
    print(f"{args.model}: WikiText-2 test = {len(ids):,} tokens; evaluating {n_windows} windows x "
          f"{args.window} = {n_windows * args.window:,} tokens on {args.device}/{args.dtype}\n")

    # One quantized copy at a time next to the bf16 model: holding every config at once
    # pushed a 1.5B model into swap on a 16 GB Mac.
    windows = [ids[w * args.window:(w + 1) * args.window] for w in range(n_windows)]
    base_bytes = model_bytes(base)
    rows = []
    print(f"{'config':<18} {'weights':>9} {'decoder':>9} {'ppl':>7} {'Δppl':>7} {'top-1 =bf16':>11} "
          f"{'KL':>8} {'tok/s':>6}")
    for name in select(args.configs):
        m, quant_s = build(base, name, tok, model_name=args.model)
        nll = kl = 0.0
        agree = count = 0
        with torch.inference_mode():
            for win in windows:
                x = win.to(dev)[None]
                targets = x[0, 1:]
                logp = F.log_softmax(m(x)[0, :-1].float(), -1)
                nll += F.nll_loss(logp, targets, reduction="sum").item()
                if m is base:
                    agree += targets.numel()
                else:
                    ref_logp = F.log_softmax(base(x)[0, :-1].float(), -1)
                    agree += (logp.argmax(-1) == ref_logp.argmax(-1)).sum().item()
                    kl += (ref_logp.exp() * (ref_logp - logp)).sum().item()
                    del ref_logp
                del logp
                count += targets.numel()
        mb = model_bytes(m)
        ppl = math.exp(nll / count)
        tps = decode_tok_s(m, cfg, dev, dtype)
        row = {"config": name, "weight_bytes": mb["total"], "decoder_bytes": mb["decoder_layers"],
               "embedding_bytes": mb["embedding_and_norms"], "perplexity": ppl,
               "top1_agreement": agree / count, "kl_vs_bf16": kl / count, "decode_tok_s": tps,
               "quantize_s": quant_s}
        rows.append(row)
        base_ppl = rows[0]["perplexity"]
        print(f"{name:<18} {mb['total'] / 2**20:7.0f}MB {mb['decoder_layers'] / 2**20:7.0f}MB {ppl:7.3f} "
              f"{ppl - base_ppl:+7.3f} {row['top1_agreement']:10.1%} {row['kl_vs_bf16']:8.4f} {tps:6.1f}"
              + (f"   (quantized in {quant_s:.0f}s)" if quant_s > 5 else ""), flush=True)
        if m is not base:
            del m
            if dev.type == "mps":
                torch.mps.empty_cache()
            elif dev.type == "cuda":
                torch.cuda.empty_cache()
    print(f"\n(embedding + lm_head, tied, kept in {args.dtype}: "
          f"{base_bytes['embedding_and_norms'] / 2**20:.0f} MB of the {base_bytes['total'] / 2**20:.0f} MB)")

    tag = args.model.split("/")[-1]
    out = ROOT / "results" / f"quant_{tag}_{args.device}_{args.dtype}.json"
    out.parent.mkdir(exist_ok=True)
    header = {"model": args.model, "device": args.device, "dtype": args.dtype,
              "eval_tokens": count, "window": args.window}
    out = write_merged(out, header, rows, ("model", "dtype", "eval_tokens", "window"))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
