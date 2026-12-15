"""Phase 5 benchmark: fused Triton add+RMSNorm vs PyTorch. NVIDIA GPU only.

    python scripts/bench_triton.py

1) Kernel microbenchmark over [rows, hidden] shapes (bf16, or fp16 on pre-Ampere GPUs): eager PyTorch,
   torch.compile of the same function, and the Triton kernel. Reports time and
   effective memory bandwidth (bytes the op must move / time).
2) End to end: greedy decode tokens/s of the whole model with the kernel off/on.

Writes results/triton_<gpu>.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nanoserve import kernels  # noqa: E402
from nanoserve.kernels.rmsnorm import add_rmsnorm_reference, add_rmsnorm_triton  # noqa: E402


def main() -> None:
    if not (torch.cuda.is_available() and kernels.HAS_TRITON):
        sys.exit("needs an NVIDIA GPU with Triton installed")
    import triton.testing

    gpu = torch.cuda.get_device_name()
    # bf16 needs compute capability 8.0+; a T4 (7.5) gets float16.
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    compiled = torch.compile(add_rmsnorm_reference)
    rows = []
    print(f"{gpu}, {str(dtype).removeprefix('torch.')}. Time in microseconds; GB/s = bytes moved / time.\n")
    print(f"{'rows x hidden':>14} | {'eager':>14} | {'torch.compile':>14} | {'triton':>14} | vs eager")
    for N in (896, 1536, 4096):
        for M in (1, 16, 256, 4096):
            x = torch.randn(M, N, device="cuda", dtype=dtype)
            r = torch.randn(M, N, device="cuda", dtype=dtype)
            w = torch.randn(N, device="cuda", dtype=dtype)
            nbytes = (4 * M * N + N) * x.element_size()  # read x, r, w; write y and the new residual
            t = {
                "eager": triton.testing.do_bench(lambda: add_rmsnorm_reference(x, r, w, 1e-6)),
                "compile": triton.testing.do_bench(lambda: compiled(x, r, w, 1e-6)),
                "triton": triton.testing.do_bench(lambda: add_rmsnorm_triton(x, r, w, 1e-6)),
            }  # milliseconds
            row = {"rows": M, "hidden": N}
            cells = []
            for k, ms in t.items():
                row[f"{k}_us"] = ms * 1000
                row[f"{k}_gbps"] = nbytes / (ms / 1000) / 1e9
                cells.append(f"{ms * 1000:7.1f} {row[f'{k}_gbps']:5.0f}GB/s")
            row["speedup_vs_eager"] = t["eager"] / t["triton"]
            row["speedup_vs_compile"] = t["compile"] / t["triton"]
            rows.append(row)
            print(f"{M:>6} x {N:<6} | " + " | ".join(cells) + f" | {row['speedup_vs_eager']:.2f}x")

    # End to end, Phase 2 engine, batch size 1.
    from nanoserve.engine import Engine
    from nanoserve.sampling import SamplingParams

    e2e = []
    for name in ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"):
        eng = Engine(name, "cuda", dtype, max_seq_len=2048)
        prompt = eng.encode_prompt("The history of computing began")
        p = SamplingParams(max_tokens=256, ignore_eos=True)
        res = {}
        for on in (False, True):
            kernels.enable_triton(on)
            eng.generate(prompt, SamplingParams(max_tokens=16))  # warm-up / compile
            runs = [eng.generate(prompt, p).decode_tokens_per_s for _ in range(3)]
            res["triton" if on else "eager"] = sorted(runs)[1]
        kernels.enable_triton(False)
        res["model"] = name
        res["speedup"] = res["triton"] / res["eager"]
        e2e.append(res)
        print(f"\n{name}: decode {res['eager']:.1f} -> {res['triton']:.1f} tok/s ({res['speedup']:.2f}x)")
        del eng
        torch.cuda.empty_cache()

    tag = gpu.replace(" ", "_")
    out = ROOT / "results" / f"triton_{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"gpu": gpu, "kernel": rows, "end_to_end": e2e}, indent=2))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
