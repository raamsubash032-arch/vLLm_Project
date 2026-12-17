# nanoserve

A small LLM inference engine built from scratch in PyTorch: a Llama-style
transformer written by hand, then a paged KV-cache, continuous batching,
speculative decoding, quantization and a custom Triton kernel. Think of it as a
small vLLM that you can read in an afternoon.

`transformers` is used only as a reference to check outputs against. The engine
itself imports nothing from it.

## Status

| Phase | What | Status |
|---|---|---|
| 1 | Llama/Qwen transformer from scratch (RoPE, RMSNorm, GQA, SwiGLU), loads HF safetensors | ✅ done, bit-exact vs HF |
| 2 | KV-cache + streaming API (FastAPI, SSE) | ✅ done, up to 8.2× faster than naive |
| 3 | Paged attention (block table, fixed-size KV blocks) | ✅ done, KV waste 62% → 1.6% |
| 4 | Continuous batching scheduler | ✅ done, 5.4× sequential, 1.5× static; TTFT 4.3 s → 0.06 s |
| 5 | Speculative decoding, INT8/INT4 quantization (round-to-nearest and GPTQ), fused Triton kernel | ✅ built and tested on Mac; GPTQ INT4 matches bf16 accuracy on 1.5B; Triton kernel and GPU numbers pending a GPU run |
| 6 | Benchmarks vs HF and vLLM: throughput, TTFT, p99; accuracy after quantization | 🟡 accuracy eval done; head-to-head benchmark written and smoke-tested, numbers pending a GPU run |
| 7 | Live dashboard, OpenAI-compatible API, Docker image | ✅ done (Docker images written, not yet built) |

### Phase 1 results (measured)

`python scripts/check_parity.py`, which runs 4 prompts and 32 greedy tokens each:

| Model | Arch | Device / dtype | max \|Δlogit\| vs HF | Top-1 agree | Greedy output |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | qwen2 (GQA 14/2, qkv bias, tied emb) | CPU fp32 | **0.0** | 100% | identical |
| SmolLM2-135M | llama (GQA 9/3) | CPU fp32 | **0.0** | 100% | identical |
| Qwen2.5-0.5B-Instruct | qwen2 | Apple MPS bf16 | ≤ 0.81 | 100% | 3/4 identical (bf16 rounding) |

Naive generation, which re-runs the whole sequence every token, does about 15 tok/s on CPU
and about 50 tok/s on an M-series GPU (MPS). That's the baseline the Phase 2 KV-cache improves on.

What it took to get exact parity: computing RoPE inverse frequencies in float32
as the reference does, since float64 gave ~6e-5 drift. Also, Qwen's
`generation_config.json` sets `repetition_penalty=1.1`, which HF `generate()`
applies even with `do_sample=False`, so a "greedy" comparison has to turn it off.

### Phase 2 results (measured)

`python scripts/bench_kvcache.py --device mps --dtype bfloat16`: Qwen2.5-0.5B-Instruct on an
Apple M5 (MPS), 248-token prompt, greedy, batch size 1, median of 3 runs:

| New tokens | Naive tok/s | KV-cache tok/s | Speedup | TTFT | Same tokens |
|---|---|---|---|---|---|
| 32  | 18.7 | 65.1 | 3.5× | 38 ms | ✅ |
| 128 | 16.6 | 69.5 | 4.2× | 38 ms | ✅ |
| 256 | 14.2 | 69.8 | 4.9× | 37 ms | ✅ |
| 512 |  8.3 | 67.9 | **8.2×** | 50 ms | ✅ |

Naive decoding slows as the sequence grows, because every step re-processes all
earlier tokens. Cached decoding stays flat at about 70 tok/s. The cache costs
**12 KiB per token** (24 layers × K,V × 2 KV heads × 64 dims × bf16). GQA
shrinks that 7× compared with 14 full KV heads.

At batch size 1 a 0.5B model on this GPU is limited by per-kernel launch
overhead and the per-token `.item()` sync, not by compute. That's why Phase 4
(batching) and Phase 5 (fused kernels) matter.

Both the KV-cache and the server are tested. Prefill in chunks plus decoding one
token at a time matches the full forward pass, and cached greedy decoding gives
the same tokens as the naive loop. Streamed text joined together equals the final
text, including emoji and CJK characters split across byte-level tokens.

Bug found while smoke-testing the server: a client that disconnected mid-stream
deadlocked the server. Starlette doesn't close a paused sync generator, so the
generator kept holding the engine lock. Generation now runs in a worker thread
that always finishes; the handler only reads a queue and sets a cancel flag on
disconnect. Phase 4's scheduler loop needs the same split anyway.

### Phase 3 results (measured)

`python scripts/bench_paged.py --device mps --dtype bfloat16`, Qwen2.5-0.5B-Instruct, Apple M5.

**Memory.** Here's how much reserved KV memory sits empty, averaged over every decode step of
2,000 synthetic requests. Prompt and output lengths are long-tailed (log-normal), with medians of
150 and 194 tokens:

| KV-cache policy | Reserved but unused |
|---|---|
| Contiguous, reserve `max_seq_len` (4096) per sequence | 88.4% |
| Contiguous, reserve `prompt + max_tokens` (1024) per sequence (Phase 2) | 62.4% |
| **Paged, 16-token blocks (Phase 3)** | **1.6%** |
| Paged, 8 / 32-token blocks | 0.7% / 3.2% |

So the same KV memory holds about **2.6× more sequences** than reserving `prompt + max_tokens`,
and about 8× more than reserving `max_seq_len`. The workload is synthetic; the distribution
parameters are in the script.

In a real run of 32 chat prompts with natural stopping, the paged cache peaked at 2,816 slots
for 2,664 real tokens (95% used). A contiguous cache would have reserved 5,328 slots (50% used).

**Throughput.** 32 prompts × 128 new tokens each, same work in every row:

| Config | Tokens/s | vs one at a time |
|---|---|---|
| Phase 2 engine, one request at a time | 72.8 | 1.0× |
| Paged, batch of 4 | 204.7 | 2.8× |
| Paged, batch of 8 | 374.4 | 5.1× |
| Paged, batch of 16 | 639.1 | 8.8× |
| Paged, batch of 32 | **1,029.8** | **14.1×** |

To be precise about cause: batching produces this speedup, because a decode step costs about
the same for 1 row as for 32. Paging is what makes large batches affordable in memory, as the
table above shows. On a 0.5B model with a 1 GiB pool, memory isn't the limit yet; it becomes
the limit with bigger models, longer contexts and more concurrent users.

**Correctness.** Physical blocks are deliberately handed out in shuffled order in the tests.
Paged results match the contiguous cache and running each sequence alone (to 1e-5) for padded
prefill of different-length prompts and batched decode. On the real model, batched paged
generation gives exactly the same tokens as generating each prompt alone, and every block is
returned to the pool afterwards.

**How it works** ([nanoserve/paged.py](nanoserve/paged.py)): KV memory is one pool
`[layer, block, 16 slots, kv_head, dim]`. Each sequence has a block table (logical block →
physical block), and blocks are allocated as it grows and freed the moment it finishes. New
K/V are scattered through a slot mapping (`block_table[p // 16] * 16 + p % 16`). For attention,
this PyTorch reference version gathers each sequence's blocks into a padded tensor and masks
the rest. vLLM's kernel reads the blocks in place without that copy; a Triton version of it is
a Phase 5 candidate, to be tested against this one.

Still missing, and coming in Phase 4: a batch is *static*. It starts together and runs until
its longest sequence finishes, so blocks freed early sit idle instead of serving a waiting
request. There's also no preemption yet when the pool runs out (`OutOfBlocks` is raised).

### Phase 4 results (measured)

`python scripts/bench_serving.py --device mps --dtype bfloat16 --rates 1 4 16`, Qwen2.5-0.5B-Instruct,
Apple M5. Requests arrive as a Poisson process, 48 per run, with output lengths of 16–384 tokens
(5,212 tokens in total, the same work for every system). Each request is timed from its arrival,
so time spent queueing counts.

At **16 requests/s** (heavy load):

| System | Throughput | TTFT mean / p99 | Time per output token, mean | Latency mean / p99 |
|---|---|---|---|---|
| Sequential (Phase 2) | 66.5 tok/s | 37.4 s / 75.3 s | 14.9 ms | 39.0 s / 75.6 s |
| Static batches ≤ 32 (Phase 3) | 232.9 tok/s | 4.32 s / 11.4 s | 31.6 ms | 7.56 s / 19.9 s |
| **Continuous (Phase 4)** | **356.2 tok/s** | **0.06 s / 0.20 s** | 48.0 ms | **4.59 s / 13.3 s** |

Across rates (throughput, tok/s / mean TTFT):

| Rate | Sequential | Static | Continuous |
|---|---|---|---|
| 1 req/s | 73.5 / 14.3 s | 109.7 / 2.43 s | 112.4 / 0.04 s |
| 4 req/s | 69.2 / 32.1 s | 214.0 / 3.63 s | 272.5 / 0.04 s |
| 16 req/s | 66.5 / 37.4 s | 232.9 / 4.32 s | 356.2 / 0.06 s |

How to read this:
- **Throughput:** at 1 req/s the arrival rate caps throughput (about 108 tok/s of demand), so
  static and continuous are about equal. The gap opens under load: 5.4× sequential and 1.5× static
  at 16 req/s.
- **Time to first token:** this is the biggest win. A new request joins the running batch at the
  next step instead of waiting for the current batch (static) or every earlier request (sequential)
  to finish. Mean TTFT drops from 4.3 s to 0.06 s, about 70× lower than static.
- **The trade-off:** time per output token rises (14.9 → 48 ms) because each step serves a bigger
  batch (up to 39 sequences here). That's the normal throughput-vs-per-token-latency trade-off.
  `max_num_seqs` sets where on it the server sits.
- **Limits of the run:** 48 requests is a short run. The p99 numbers rest on a handful of
  requests, and the longest (384-token) outputs dominate end-to-end latency. Phase 6 repeats this
  on an NVIDIA GPU with more requests and vLLM as a reference.

**How it works:**
- **One rule for every request** ([nanoserve/scheduler.py](nanoserve/scheduler.py)): a request is
  "token ids, the first `num_computed` of which are in the KV-cache". Each step computes the next
  chunk of every scheduled request. A new prompt, a decode step and a preempted request being
  recomputed are all the same operation.
- **Each step:** the scheduler keeps running requests going (oldest first), then admits waiting
  requests in arrival order while there are batch slots, prefill budget and free blocks.
- **Chunked prefill:** long prompts are split across steps (`max_prefill_tokens`), so one huge
  prompt can't stall everyone's stream.
- **Preemption:** when blocks run out, the newest running request is preempted. Its blocks are
  freed and it is recomputed later, losing time but no output.
- **The engine loop** ([nanoserve/llm_engine.py](nanoserve/llm_engine.py)) runs prefill chunks and
  single-token decodes as two padded forward passes per step, so a 400-token prompt doesn't pad
  dozens of 1-token decode rows. It runs on one thread that owns the model and cache; HTTP
  handlers only add and abort requests.

**Correctness** (all exact, not approximate):
- With staggered arrivals, prompts split into 7-token chunks and a 4-sequence cap, every
  request's tokens equal generating it alone.
- With a pool of 12 blocks for requests needing far more, preemption is forced, and every output
  still equals generating it alone, token for token.
- Five concurrent HTTP clients get exactly the text each would get alone.
- A client that disconnects mid-stream is aborted at the next step and its blocks are freed.
  Checked on a live server: stopped after 4 of 300 tokens, 0 blocks left in use.

Not done yet: prefill and decode run as two forward passes rather than one flattened
("varlen") pass, and attention still gathers blocks into a padded tensor. A fused paged-attention
kernel would remove both costs; that's a Phase 5 candidate.

### Phase 5 results (measured on Mac; GPU numbers pending)

**Speculative decoding** ([nanoserve/speculative.py](nanoserve/speculative.py)): Qwen2.5-0.5B drafts
k tokens, and Qwen2.5-1.5B checks them in one forward pass. Greedy acceptance keeps the target's
argmax; sampling uses rejection sampling, so the output is distributed exactly as the target's.
`python scripts/bench_speculative.py --device mps`, 8 chat prompts, 128 tokens, Apple M5, bf16:

| Config | Tokens/s | Speedup | Drafts accepted | Tokens per target pass |
|---|---|---|---|---|
| 1.5B alone | 30.5 | 1.00× | – | 1.00 |
| k = 2 | 33.4 | 1.10× | 72% | 2.41 |
| k = 3 | 32.6 | 1.07× | 66% | 2.94 |
| k = 4 | 31.6 | 1.04× | 61% | 3.36 |
| k = 6 | 25.4 | 0.83× | 48% | 3.79 |

- **The speedup is small on this Mac, and that is expected.** The draft costs about 47% of a target
  step, because at batch size 1 on MPS both models are bound by kernel-launch overhead, not by their
  size. A speedup needs a draft that is much cheaper per token than the target. Each target pass does
  yield 2.4–3.8 tokens, so the algorithm is working; the hardware regime is what limits it. A first
  run measured up to 1.22× (at k = 4), so MPS timing also varies run to run.
- **Exactness:** in float32 all 8 outputs are identical to the 1.5B model alone. In bf16, 4 of 8
  diverge, each at an exact near-tie (top-2 logit gap 0 to 0.125, the bf16 rounding step there):
  verifying 5 tokens in one pass rounds differently from decoding them one at a time. Tests cover
  greedy equality for k = 1–7 with a deliberately bad draft, 100% acceptance for a perfect draft, and
  a 40,000-sample check that rejection sampling reproduces the target distribution.

**Weight-only quantization** ([nanoserve/quantize.py](nanoserve/quantize.py)): INT8 per output row,
and INT4 in groups of 128 or 32 with a scale and zero point per group, two weights per byte.
Embedding and lm_head stay in bf16. `python scripts/eval_quant.py --device mps`, Qwen2.5-0.5B,
WikiText-2 test, 65,536 tokens:

| Config | Weights (decoder) | Perplexity | Δ | Top-1 same as bf16 | KL vs bf16 | Decode tok/s |
|---|---|---|---|---|---|---|
| bf16 | 942 MB (683) | 16.28 | – | 100% | 0 | 52.7 |
| **INT8** | 602 MB (342) | 16.23 | −0.06 | 96.2% | 0.006 | 52.1 |
| INT4 g128, symmetric | 441 MB (181) | 22.87 | +6.58 | 70.7% | 0.357 | 4.0 |
| INT4 g128 | 441 MB (181) | 19.66 | +3.38 | 76.6% | 0.217 | 4.4 |
| INT4 g32 | 473 MB (213) | 18.38 | +2.10 | 82.1% | 0.128 | 4.0 |

Same eval on **Qwen2.5-1.5B** (32,768 tokens):

| Config | Weights (decoder) | Perplexity | Δ | Top-1 same as bf16 | KL vs bf16 | Decode tok/s |
|---|---|---|---|---|---|---|
| bf16 | 2,944 MB (2,499) | 10.80 | – | 100% | 0 | 33.2 |
| **INT8** | 1,696 MB (1,251) | 10.82 | +0.02 | 93.2% | 0.031 | **45.7 (1.37×)** |
| INT4 g128, symmetric | 1,109 MB (664) | 13.30 | +2.50 | 76.9% | 0.242 | 1.4 |
| INT4 g128 | 1,109 MB (664) | 12.36 | +1.56 | 79.1% | 0.197 | 1.5 |
| INT4 g32 | 1,226 MB (781) | 12.11 | +1.31 | 81.5% | 0.173 | 1.5 |

- **INT8 is the clear win:** half the decoder memory with no measurable quality loss, at the same
  speed. It uses PyTorch's fused INT8 weight-only matmul, which is 1.9× faster than a bf16 matmul in
  isolation (35.8 vs 67.5 µs). On 0.5B the end-to-end speed is unchanged, because a model that small
  is launch-bound at batch 1. **On 1.5B, INT8 decodes 1.37× faster than bf16** (45.7 vs 33.2 tok/s):
  the bigger model is bound by memory bandwidth, so reading half the bytes shows up end to end.
- **INT4 with round-to-nearest hurts small models, and smaller ones more:** the best INT4 config
  costs +2.10 perplexity on 0.5B but +1.31 on 1.5B, consistent with larger models being more robust.
  Adding a zero point (asymmetric) cuts the loss by 35–50% compared with symmetric, and smaller groups
  help further on perplexity, though the Phase 6 accuracy eval below disagrees about the zero point.
  GPTQ (below) closes most of the gap.
- **INT4 is slow here:** it dequantizes the whole weight before each matmul. Only a fused INT4 kernel
  (Triton, on NVIDIA) makes it fast.

**GPTQ** ([nanoserve/gptq.py](nanoserve/gptq.py)): instead of rounding each weight on its own, it
quantizes a layer's input columns one at a time and, after each, adjusts the columns not yet
quantized to cancel the error in the layer's *output* on real activations (second-order, via a
Cholesky factor of the inverse Hessian H = XXᵀ). Calibration is 128 windows × 512 tokens of
WikiText-2 *train*, so it never sees the test text that perplexity is measured on. Layers are
calibrated in order on the outputs of the already-quantized layers ("true sequential"), and
`act_order` quantizes the columns with the largest activations first. The output is the same INT4
format as round-to-nearest, so the engine, kernels and evals run it unchanged.

| Qwen2.5-0.5B | Weights (decoder) | Perplexity | Δ | Top-1 same as bf16 | KL vs bf16 | Calibration |
|---|---|---|---|---|---|---|
| INT4 g128, round-to-nearest | 441 MB (181) | 19.66 | +3.38 | 76.6% | 0.217 | – |
| GPTQ g128 | 441 MB (181) | 17.46 | +1.18 | 84.8% | 0.091 | 112 s |
| GPTQ g128, act-order | 441 MB (181) | 17.52 | +1.23 | 85.6% | 0.083 | 128 s |
| INT4 g32, round-to-nearest | 473 MB (213) | 18.38 | +2.10 | 82.1% | 0.128 | – |
| GPTQ g32 | 473 MB (213) | 16.98 | +0.70 | 88.2% | 0.056 | 129 s |
| GPTQ g32, act-order | 473 MB (213) | 17.08 | +0.79 | 88.4% | 0.052 | 111 s |

| Qwen2.5-1.5B | Weights (decoder) | Perplexity | Δ | Top-1 same as bf16 | KL vs bf16 | Calibration |
|---|---|---|---|---|---|---|
| INT4 g128, round-to-nearest | 1,109 MB (664) | 12.36 | +1.56 | 79.1% | 0.197 | – |
| GPTQ g128 | 1,109 MB (664) | 11.96 | +1.16 | 84.5% | 0.131 | 422 s |
| **GPTQ g128, act-order** | **1,109 MB (664)** | **11.36** | **+0.56** | **87.6%** | **0.078** | 418 s |
| INT4 g32, round-to-nearest | 1,226 MB (781) | 12.11 | +1.31 | 81.5% | 0.173 | – |
| GPTQ g32 | 1,226 MB (781) | 11.36 | +0.55 | 87.8% | 0.080 | 346 s |
| GPTQ g32, act-order | 1,226 MB (781) | 11.13 | +0.33 | 89.3% | 0.058 | 403 s |

- **The best GPTQ variant cuts the perplexity cost of INT4 by 64–75%** at the same size: on 1.5B,
  +0.56 instead of +1.56 at group 128. Plain GPTQ g128 on 1.5B gains less (+1.16, 26% less). Every
  GPTQ g128 config beats round-to-nearest at group 32 (more weights) on perplexity, agreement and KL.
- **Act-order matters on 1.5B** (+1.16 → +0.56 at group 128) but not on 0.5B, where it is within noise.
- **The ARC-Easy eval (Phase 6, below) confirms it on a task:** round-to-nearest at group 128 lost
  12.2 accuracy points on 1.5B; GPTQ with act-order loses none (+0.3 ± 1.2).
- **Cost:** about 2 minutes (0.5B) and 7 minutes (1.5B) of calibration on this Mac, once. The column
  loop is thousands of tiny sequential steps, so it runs on the CPU (4× faster than MPS here), and
  modules sharing an input (q/k/v, gate/up) are quantized as one stacked matrix, which a test checks
  gives identical codes. Results are cached in `checkpoints/gptq/`.
- **Tests** ([tests/test_gptq.py](tests/test_gptq.py)): with an identity Hessian GPTQ reduces exactly
  to round-to-nearest; on correlated inputs it cuts layer output error by ~47% (~75% with
  act-order); stacking modules changes nothing; a whole model ends closer to full precision.

**Triton kernel** ([nanoserve/kernels/rmsnorm.py](nanoserve/kernels/rmsnorm.py)): a fused
residual-add + RMSNorm. It replaces about 7 eager kernel launches with one that reads each row once,
with rounding matched to the PyTorch path, and it switches on with `kernels.enable_triton()` for CUDA
tensors. **Triton doesn't run on macOS, so this kernel has not been executed yet.** Its 31 GPU tests
(bit-exact residual, normalized output within 1 ulp, whole-model logits unchanged) and its benchmark
(`scripts/bench_triton.py`: eager vs `torch.compile` vs Triton, plus end-to-end decode) run in
`scripts/run_gpu.sh`.

### Phase 6 results (accuracy measured on Mac; head-to-head pending a GPU run)

**Accuracy beyond perplexity** ([scripts/eval_accuracy.py](scripts/eval_accuracy.py)): all 2,376
ARC-Easy test questions, zero-shot, scored by log-likelihood of each answer choice (`acc_norm`
normalizes by answer length). Quantized weights are dequantized into plain linears (`fake_quantize`),
which a test checks gives the same weights as the QuantLinear path used for perplexity. Δ is paired
against bf16, with a 95% CI.

| Qwen2.5-1.5B | acc | acc_norm | Δacc_norm vs bf16 | same pick as bf16 | perplexity Δ (Phase 5) |
|---|---|---|---|---|---|
| bf16 | 76.5% | 76.1% | – | – | – |
| INT8 | 76.4% | 75.9% | −0.3 ± 0.6 pts | 97.3% | +0.02 |
| INT4 g128, symmetric | 72.9% | 69.3% | −6.8 ± 1.5 pts | 82.7% | +2.50 |
| INT4 g128 | 67.4% | 64.0% | **−12.2 ± 1.7 pts** | 77.6% | +1.56 |
| INT4 g32 | 72.5% | 71.8% | −4.3 ± 1.3 pts | 87.7% | +1.31 |
| GPTQ g128 | 72.5% | 70.7% | −5.4 ± 1.4 pts | 84.8% | +1.16 |
| **GPTQ g128, act-order** | **76.7%** | **76.4%** | **+0.3 ± 1.2 pts** | **89.7%** | **+0.56** |
| GPTQ g32 | 75.2% | 75.1% | −1.0 ± 1.1 pts | 90.7% | +0.55 |
| GPTQ g32, act-order | 75.0% | 75.2% | −1.0 ± 1.1 pts | 91.2% | +0.33 |

| Qwen2.5-0.5B | acc | acc_norm | Δacc_norm vs bf16 | same pick as bf16 |
|---|---|---|---|---|
| bf16 | 65.8% | 59.3% | – | – |
| INT8 | 66.0% | 59.3% | +0.0 ± 0.6 pts | 97.1% |
| INT4 g128, symmetric | 63.3% | 61.1% | +1.7 ± 1.7 pts | 76.6% |
| INT4 g128 | 62.0% | 59.0% | −0.4 ± 1.4 pts | 82.6% |
| INT4 g32 | 64.9% | 57.8% | −1.6 ± 1.4 pts | 85.3% |
| GPTQ g128 | 61.3% | 57.8% | −1.6 ± 1.6 pts | 79.5% |
| GPTQ g128, act-order | 64.4% | 60.3% | +0.9 ± 1.3 pts | 85.6% |
| GPTQ g32 | 65.3% | 59.8% | +0.5 ± 1.2 pts | 87.9% |
| GPTQ g32, act-order | 64.8% | 61.2% | +1.9 ± 1.3 pts | 85.2% |

- **INT8 is free:** no measurable accuracy change on either model, and 97% of answers are identical.
- **Round-to-nearest INT4 costs real accuracy on 1.5B:** 4.3 points at best (group size 32).
- **GPTQ with act-order removes that loss:** +0.3 ± 1.2 points at group 128, the same size as the
  round-to-nearest config that lost 12.2. It keeps 90% of bf16's answers, against 78%.
- **Act-order is what does it at group 128:** plain GPTQ g128 still loses 5.4 points. At group 32
  both GPTQ variants are within about a point of bf16.
- **Perplexity and accuracy disagree:** on perplexity the zero point beat symmetric INT4 at group size
  128, but on ARC-Easy it is 5.4 points *worse*. Small perplexity differences don't reliably predict
  task accuracy, which is why this eval exists.
- **0.5B is too weak to separate configs:** near chance on many questions, its INT4 deltas are mostly
  noise (acc and acc_norm even disagree in sign), but 15–23% of its answers still change.

**Head-to-head serving benchmark** ([scripts/bench_compare.py](scripts/bench_compare.py)): one
workload (200 chat requests, output lengths 16–512, greedy, `ignore_eos` so every system generates
the same tokens) against four systems on the same GPU and model: Hugging Face `generate` one request
at a time, Hugging Face `generate` on padded batches, nanoserve, and vLLM. It runs an offline
scenario (everything at once: peak throughput) and an online one (Poisson arrivals: TTFT and p99
latency). Both servers are driven over the same OpenAI-compatible streaming API; the HF baselines run
in-process, which only flatters them. A smoke test on the Mac exercised every path except vLLM. The
real numbers come from `scripts/run_gpu.sh`, and `scripts/report.py` turns all results into
`results/REPORT.md` with resume bullets built only from measured numbers.

## Running on an NVIDIA GPU (Phase 5 kernel, Phase 6 numbers)

In Colab, pick **Runtime → Change runtime type → T4 GPU**, then run this in a cell:

```bash
!git clone https://github.com/raamsubash032-arch/vLLm_Project.git && cd vLLm_Project && bash scripts/run_gpu.sh
```

It runs every test (including the Triton ones) and every benchmark with `--device cuda`, using bf16
on Ampere and newer GPUs and fp16 on a T4. It also installs vLLM into a separate environment for the
Phase 6 comparison; if that install fails, the comparison runs without vLLM (`SKIP_VLLM=1` skips it on
purpose). The whole run ends with `results/REPORT_cuda.md`: every table plus resume bullets. Results go to `vLLm_Project/results/*.json`, named by
device. To bring them back, zip and download them from another cell:

```python
!cd vLLm_Project && zip -r results.zip results
from google.colab import files; files.download("vLLm_Project/results.zip")
```

On Kaggle or a rented GPU box, the same `git clone ... && bash scripts/run_gpu.sh` works from a shell.

## Serving (Phase 7)

```bash
.venv/bin/python -m nanoserve.server --model Qwen/Qwen2.5-0.5B-Instruct --port 8000 --served-model-name nanoserve
```

Then open **http://localhost:8000/dashboard**.

### OpenAI-compatible API

Any OpenAI client works unchanged ([nanoserve/openai_api.py](nanoserve/openai_api.py)):

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
for chunk in client.chat.completions.create(
        model="nanoserve", stream=True,
        messages=[{"role": "user", "content": "Explain a KV-cache in one sentence."}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

- **Routes:** `GET /v1/models`, `POST /v1/chat/completions` and `POST /v1/completions`, each streaming
  or not.
- **Wire format:** the same as OpenAI's: role and content `delta` chunks, `finish_reason`, `usage`,
  `stream_options.include_usage`, and errors as `{"error": {message, type, param, code}}`.
- **Parameters:** `max_tokens` or `max_completion_tokens`, `temperature` (default 1.0, as in
  OpenAI), `top_p`, `seed` and `stop` (up to 4 strings). `top_k` is accepted as an extension, as
  vLLM does.
- **Stop strings:** these can arrive split across tokens, so text that might be the start of one is
  held back until it either completes the stop or can't.
- **Rejected, not ignored:** what the engine can't honour (`n > 1`, `logprobs`, presence or frequency
  penalties, tools) returns a 400 instead of being silently dropped.
- **Tested with the official `openai` client:** streamed text equals the non-streamed text, which
  equals the engine's own output. The tests also cover stop strings (streamed and not), seeded
  reproducibility, the legacy completions endpoint and the error format.

### Live dashboard

![nanoserve dashboard under load](docs/dashboard.png)

`/dashboard` is a single HTML page served by the engine itself, with no build step and no external
scripts. It polls `/stats` 4 times a second and shows:
- running and waiting requests;
- throughput, step time, and KV blocks in use;
- a table of every request in the engine, with its progress and preemptions;
- a **load generator** that sends a burst of streaming chat requests through the OpenAI API, so you
  can watch requests join and leave the batch.

The screenshot is a real run: 40 concurrent streaming requests from the `openai` client, peaking at
35 running in one batch and 826 tokens/s on the M5 GPU. The mean time to first token was 0.64 s, and
every KV block was returned afterwards.

### Docker

```bash
docker build -t nanoserve .
```

```bash
docker run -p 8000:8000 -v hf-cache:/models nanoserve
```

That's the CPU image, with Qwen2.5-0.5B by default. For NVIDIA GPUs, which use 1.5B in bf16, the
Triton kernel and a 4 GiB KV pool by default:

```bash
docker build -f Dockerfile.cuda -t nanoserve:cuda .
```

```bash
docker run --gpus all -p 8000:8000 -v hf-cache:/models nanoserve:cuda
```

Weights download into the `/models` volume on first start and are reused after. Arguments after the
image name replace the defaults, for example `--model Qwen/Qwen2.5-1.5B-Instruct --dtype float16`.
Both images run as a non-root user and have a health check on `/health`. **Neither has been built
yet:** Docker Desktop wasn't running on the development machine.

### Native API

`POST /generate` is the engine's own simpler API, from Phase 2. It takes `prompt` (raw text) or
`messages` (rendered with the model's chat template), plus `max_tokens`, `temperature` (0 = greedy),
`top_k`, `top_p`, `seed` and `stream`. Streaming responses are SSE events `{"text", "token_id"}`,
then `{"done", "finish_reason", "usage", "timings"}`, then `[DONE]`. `GET /health` reports the model
and device, and `GET /stats` is the JSON behind the dashboard.

**Server options:** `--kv-memory-gib` (KV pool size), `--max-num-seqs` (largest batch),
`--served-model-name` (the id `/v1/models` reports) and `--triton` (fused kernels, CUDA only).

## Layout

```
nanoserve/
  config.py   ModelConfig parsed from HF config.json (llama, qwen2; llama3 RoPE scaling)
  model.py    RMSNorm, RoPE, GQA attention, SwiGLU, decoder, contiguous KVCache, naive generate
  loader.py   safetensors -> our module names (explicit mapping), meta-device init
  tokenizer.py  `tokenizers` + Jinja chat templates, incremental (UTF-8 safe) detokenizer
  sampling.py greedy / temperature / top-k / top-p
  engine.py   prefill + decode loop, stop tokens, cancellation, TTFT and tok/s stats
  paged.py    BlockAllocator, PagedKVCache: block tables, slot mapping, gather + mask
  batch.py    PagedEngine: static batches on the paged cache, blocks freed per sequence
  scheduler.py  continuous batching policy: admission, chunked prefill, preemption (no tensors)
  llm_engine.py LLMEngine: runs the schedule each step, streams tokens, background thread
  speculative.py  draft-then-verify decoding, greedy and rejection sampling
  quantize.py INT8 per-channel / INT4 group-wise weight-only, QuantLinear, fused INT8 matmul
  gptq.py     GPTQ: error-compensating INT4 with act-order, layer-by-layer calibration
  kernels/    Triton fused add+RMSNorm (CUDA only; PyTorch fallback everywhere else)
  server.py   FastAPI app: /health, /stats, /dashboard, /generate, and the /v1 routes
  openai_api.py OpenAI-compatible /v1/chat/completions, /v1/completions, /v1/models; stop strings
  static/dashboard.html  live dashboard (plain HTML + canvas, polls /stats)
  device.py   cuda > mps > cpu
scripts/
  check_parity.py   logits + greedy-generation comparison against HF
  bench_kvcache.py  naive vs KV-cached generation speed
  bench_paged.py    KV memory waste by policy; batched throughput on the paged cache
  bench_serving.py  Poisson arrivals: sequential vs static vs continuous batching
  bench_speculative.py  0.5B draft + 1.5B target vs 1.5B alone, k sweep
  eval_quant.py     memory, WikiText-2 perplexity, agreement with bf16, decode speed
  bench_triton.py   Triton kernel vs eager / torch.compile, end-to-end (GPU only)
  bench_compare.py  same workload on HF generate, nanoserve and vLLM: throughput, TTFT, p99
  eval_accuracy.py  ARC-Easy zero-shot accuracy for bf16 / INT8 / INT4, paired 95% CIs
  quant_configs.py  the quantization configs both evals share (RTN and GPTQ), GPTQ cache, result merging
  report.py         results/*.json -> REPORT.md tables + resume bullets (measured numbers only)
  run_gpu.sh        every test and benchmark on an NVIDIA GPU
tests/
  test_model.py     attention vs SDPA, RoPE properties, causality, tied weights, HF parity
  test_engine.py    cache == full forward, sampling, streaming text, SSE server, cancellation
  test_paged.py     allocator, scattered blocks == contiguous, padded batches, batched == alone
  test_continuous.py  staggered arrivals, chunked prefill, forced preemption, abort, threads == alone
  test_speculative.py greedy == target alone, perfect draft, rejection-sampling distribution
  test_quantize.py    pack/unpack, error bounds, asymmetric vs symmetric, fused == dequant
  test_gptq.py        GPTQ == RTN with identity Hessian, beats RTN on output error, whole model
  test_triton.py      kernel vs reference, whole model with kernel on/off (GPU only)
  test_openai_api.py  official openai client: chat, completions, streaming, stop, seed, errors
Dockerfile, Dockerfile.cuda  CPU and NVIDIA images
```

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install torch safetensors huggingface_hub tokenizers jinja2 fastapi uvicorn transformers pytest httpx
.venv/bin/python -m pytest -q
.venv/bin/python scripts/check_parity.py --model Qwen/Qwen2.5-0.5B-Instruct
```

## Hardware plan

Phases 1–4 and 7 run on a Mac (CPU/MPS). Triton and vLLM need an NVIDIA GPU, so
Phase 5's kernel and all of Phase 6's headline benchmarks should run on a free
Colab/Kaggle T4 or a rented GPU. Resume numbers should come from those runs only.
