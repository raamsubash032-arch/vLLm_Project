"""Quantization configs shared by eval_quant.py (perplexity) and eval_accuracy.py (ARC-Easy).

Each eval can run a subset (--configs) and merges its rows into the existing
results file, so adding a config doesn't mean re-running the others.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import torch

from nanoserve.gptq import calibration_batch, gptq_quantize_model
from nanoserve.quantize import quantize_model

CACHE = Path(__file__).resolve().parents[1] / "checkpoints" / "gptq"  # gitignored

# name: (method, bits, group size, symmetric, act_order)
CONFIGS = {
    "bf16": (None, None, None, None, None),
    "int8": ("rtn", 8, None, True, False),
    "int4-g128-sym": ("rtn", 4, 128, True, False),
    "int4-g128": ("rtn", 4, 128, False, False),
    "int4-g32": ("rtn", 4, 32, False, False),
    "gptq-int4-g128": ("gptq", 4, 128, False, False),
    "gptq-int4-g128-act": ("gptq", 4, 128, False, True),
    "gptq-int4-g32": ("gptq", 4, 32, False, False),
    "gptq-int4-g32-act": ("gptq", 4, 32, False, True),
}

_calib_cache: dict = {}


def build(base, name: str, tokenizer, calib_samples: int = 128, calib_len: int = 512, model_name: str = ""):
    """Return (model, seconds spent quantizing). bf16 returns base itself; others a quantized copy.

    GPTQ results are saved under checkpoints/gptq/ (keyed by model, dtype, config and
    calibration size) and reloaded next time, so the perplexity and accuracy evals share one
    calibration run. The reported seconds are those of the original calibration.
    """
    method, bits, g, sym, act = CONFIGS[name]
    if method is None:
        return base, 0.0
    t0 = time.perf_counter()
    m = copy.deepcopy(base)
    if method == "rtn":
        quantize_model(m, bits, g or 128, sym)
        return m, time.perf_counter() - t0
    dtype = next(base.parameters()).dtype
    path = CACHE / f"{model_name.split('/')[-1] or 'model'}_{str(dtype).split('.')[-1]}_{name}_{calib_samples}x{calib_len}.pt"
    if model_name and path.exists():
        saved = torch.load(path, map_location=next(base.parameters()).device)
        quantize_model(m, bits, g, sym)  # QuantLinear shells of the right shapes...
        missing, unexpected = m.load_state_dict(saved["state"], strict=False)  # ...filled with the GPTQ codes
        if unexpected or any(".attn." in k or ".mlp." in k for k in missing):
            raise RuntimeError(f"{path} doesn't match this model; delete it to recalibrate")
        return m, saved["seconds"]
    key = (id(tokenizer), calib_samples, calib_len)
    if key not in _calib_cache:
        _calib_cache[key] = calibration_batch(tokenizer, calib_samples, calib_len)
    gptq_quantize_model(m, _calib_cache[key], group_size=g, symmetric=sym, act_order=act)
    seconds = time.perf_counter() - t0
    if model_name:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Only the quantized linears: the embedding and norms are unchanged from the base model.
        state = {k: v for k, v in m.state_dict().items() if ".attn." in k or ".mlp." in k}
        torch.save({"state": state, "seconds": seconds}, path)
    return m, seconds


def select(requested: list[str] | None) -> list[str]:
    """Configs to run, in table order; bf16 is always included (every delta is measured against it)."""
    if not requested:
        return list(CONFIGS)
    unknown = set(requested) - set(CONFIGS)
    if unknown:
        raise SystemExit(f"unknown configs {sorted(unknown)}; choose from {list(CONFIGS)}")
    return ["bf16"] + [n for n in CONFIGS if n in requested and n != "bf16"]


def write_merged(out: Path, header: dict, rows: list[dict], same_keys: tuple[str, ...]) -> Path:
    """Merge rows into an existing results file measured the same way (keyed by config) and write it.

    If the existing file was measured differently (other eval size, question count, ...), it is
    left alone and the new results go to <name>.new.json instead: a quick trial run must never
    clobber a full one.
    """
    merged = {r["config"]: r for r in rows}
    if out.exists():
        old = json.loads(out.read_text())
        if all(old.get(k) == header.get(k) for k in same_keys):
            old_rows = {r["config"]: r for r in old["rows"]}
            merged = old_rows | merged
            # Keep the original bf16 row: its quality numbers are deterministic (same in every run),
            # and the existing rows' speed ratios were measured against its speed, not this run's.
            if "bf16" in old_rows:
                merged["bf16"] = old_rows["bf16"]
        else:
            out = out.with_suffix(".new.json")
            print(f"(existing results were measured differently; not merging, writing {out.name})")
    order = list(CONFIGS)
    data = header | {"rows": sorted(merged.values(), key=lambda r: order.index(r["config"])
                                    if r["config"] in order else len(order))}
    out.write_text(json.dumps(data, indent=2))
    return out
