"""Phase 6 eval: multiple-choice accuracy (ARC-Easy) for bf16 vs INT8 vs INT4 (RTN and GPTQ).

    python scripts/eval_accuracy.py --device mps --dtype bfloat16
    python scripts/eval_accuracy.py --model Qwen/Qwen2.5-1.5B-Instruct --device cuda --dtype float16

Zero-shot log-likelihood scoring, as lm-evaluation-harness does it: for each
question, the prompt "Question: ...\\nAnswer:" is followed by each candidate
answer, and the model's summed log-probability of the answer tokens picks one.

* acc       highest summed log-prob
* acc_norm  highest log-prob per character of the answer (removes the bias toward short answers)

Quantized configs are evaluated with `fake_quantize`: weights rounded exactly as
the quantized model rounds them, then run in bf16. Same accuracy, much faster
than the dequantize-every-step kernel. Also reports how often each config picks
the same answer as bf16, and the 95% interval of the accuracy difference vs bf16
(paired, so it is much tighter than either accuracy's own interval).

Configs come from scripts/quant_configs.py; --configs runs a subset (bf16 always
runs). Writes results/accuracy_<model>_<device>_<dtype>.json, merging into an
existing file measured on the same questions.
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
from nanoserve.quantize import fake_quantize  # noqa: E402
from nanoserve.tokenizer import Tokenizer  # noqa: E402
from quant_configs import build, select, write_merged  # noqa: E402
DATA = ROOT / "data/ARC-Easy/test-00000-of-00001.parquet"


def load_questions(tok: Tokenizer, limit: int | None):
    if not DATA.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet",
                        repo_type="dataset", local_dir=ROOT / "data")
    import pyarrow.parquet as pq
    rows = pq.read_table(DATA).to_pylist()[:limit]
    out = []
    for r in rows:
        ctx = tok.encode(f"Question: {r['question']}\nAnswer:", add_special_tokens=False)
        choices = [tok.encode(" " + c, add_special_tokens=False) for c in r["choices"]["text"]]
        out.append({"ctx": ctx, "choices": choices, "chars": [len(c) for c in r["choices"]["text"]],
                    "answer": r["choices"]["label"].index(r["answerKey"])})
    return out


@torch.inference_mode()
def score(model, q, dev) -> tuple[int, int]:
    """One padded forward pass over context + each choice. Returns (pred by acc, pred by acc_norm)."""
    seqs = [q["ctx"] + c for c in q["choices"]]
    T = max(len(s) for s in seqs)
    batch = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        batch[i, : len(s)] = torch.tensor(s)  # right padding never affects earlier positions (causal)
    logp = F.log_softmax(model(batch.to(dev)).float(), -1).cpu()
    n_ctx = len(q["ctx"])
    totals = []
    for i, c in enumerate(q["choices"]):
        # Token at position p is predicted by the logits at p - 1.
        pos = torch.arange(n_ctx - 1, n_ctx - 1 + len(c))
        totals.append(logp[i, pos, torch.tensor(c)].sum().item())
    acc_pred = max(range(len(totals)), key=lambda i: totals[i])
    norm_pred = max(range(len(totals)), key=lambda i: totals[i] / q["chars"][i])
    return acc_pred, norm_pred


def paired_ci(a: list[bool], b: list[bool]) -> tuple[float, float]:
    """Accuracy difference b - a and its 95% half-width, from per-question paired differences."""
    d = [int(y) - int(x) for x, y in zip(a, b)]
    n = len(d)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / max(1, n - 1)
    return mean, 1.96 * math.sqrt(var / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--limit", type=int, default=None, help="first N questions (default: all 2,376)")
    ap.add_argument("--configs", nargs="*", default=None, help="subset to run (bf16 always runs)")
    args = ap.parse_args()
    dev, dtype = torch.device(args.device), getattr(torch, args.dtype)

    base, cfg, model_dir = load_model(args.model, device=dev, dtype=dtype, max_positions=1024)
    tok = Tokenizer(model_dir)
    questions = load_questions(tok, args.limit)
    n = len(questions)
    print(f"{args.model} on {args.device}/{args.dtype}: ARC-Easy test, {n} questions, zero-shot\n")
    print(f"{'config':<18} {'acc':>7} {'acc_norm':>9} {'Δacc_norm vs bf16':>20} {'same pick as bf16':>18} {'time':>6}")

    rows, base_norm, base_preds = [], None, None
    for name in select(args.configs):
        m, _ = build(base, name, tok, model_name=args.model)
        if m is not base:
            fake_quantize(m)
        t0 = time.perf_counter()
        preds = [score(m, q, dev) for q in questions]
        dt = time.perf_counter() - t0
        correct = [p[0] == q["answer"] for p, q in zip(preds, questions)]
        correct_norm = [p[1] == q["answer"] for p, q in zip(preds, questions)]
        row = {"config": name, "acc": sum(correct) / n, "acc_norm": sum(correct_norm) / n, "n": n}
        if base_norm is None:
            base_norm, base_preds = correct_norm, preds
            delta_txt, same_txt = "–", "–"
        else:
            d, hw = paired_ci(base_norm, correct_norm)
            same = sum(p[1] == b[1] for p, b in zip(preds, base_preds)) / n
            row.update({"delta_acc_norm": d, "delta_ci95": hw, "same_pick_as_bf16": same})
            delta_txt, same_txt = f"{100 * d:+.1f} ± {100 * hw:.1f} pts", f"{same:.1%}"
        rows.append(row)
        print(f"{name:<18} {row['acc']:7.1%} {row['acc_norm']:9.1%} {delta_txt:>20} {same_txt:>18} {dt:5.0f}s",
              flush=True)
        if m is not base:
            del m
            if dev.type == "mps":
                torch.mps.empty_cache()
            elif dev.type == "cuda":
                torch.cuda.empty_cache()

    se = math.sqrt(rows[0]["acc_norm"] * (1 - rows[0]["acc_norm"]) / n)
    print(f"\n(one config's own 95% interval is about ±{196 * se:.1f} pts; the paired Δ interval is tighter)")
    tag = args.model.split("/")[-1]
    out = ROOT / "results" / f"accuracy_{tag}_{args.device}_{args.dtype}.json"
    out.parent.mkdir(exist_ok=True)
    header = {"model": args.model, "device": args.device, "dtype": args.dtype,
              "task": "arc_easy", "split": "test", "n": n}
    out = write_merged(out, header, rows, ("model", "dtype", "task", "n"))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
