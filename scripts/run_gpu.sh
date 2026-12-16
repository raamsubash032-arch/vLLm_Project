#!/usr/bin/env bash
# Run the whole test suite and every benchmark on an NVIDIA GPU (Colab, Kaggle, or a rented box).
#
#   In Colab: Runtime -> Change runtime type -> T4 GPU, then in a cell:
#     !git clone https://github.com/raamsubash032-arch/vLLm_Project.git && cd vLLm_Project && bash scripts/run_gpu.sh
#
# Results land in results/*.json, named by device. Nothing here needs a Hugging Face token.
set -euo pipefail
cd "$(dirname "$0")/.."

nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q torch safetensors huggingface_hub tokenizers jinja2 fastapi uvicorn transformers pytest httpx pyarrow triton openai

# bf16 needs compute capability 8.0+ (A100, L4, RTX 30xx/40xx). The T4 (7.5) emulates it slowly: use float16 there.
DTYPE=$(python -c "import torch; print('bfloat16' if torch.cuda.get_device_capability()[0] >= 8 else 'float16')")
echo "using dtype=$DTYPE"

python - <<'EOF'
from huggingface_hub import hf_hub_download
hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                repo_type="dataset", local_dir="data")
hf_hub_download("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet",
                repo_type="dataset", local_dir="data")
EOF

# vLLM pins its own torch, so it gets a separate environment. If the install fails,
# the comparison just runs without vLLM. Set SKIP_VLLM=1 to skip it on purpose.
VLLM_PY=""
if [ "${SKIP_VLLM:-0}" != "1" ]; then
  echo "== installing vLLM into its own environment (a few minutes)"
  if pip install -q uv && uv venv -q /tmp/vllm-env --python 3.12 \
     && VIRTUAL_ENV=/tmp/vllm-env uv pip install -q vllm; then
    VLLM_PY=/tmp/vllm-env/bin/python
  else
    echo "!! vLLM install failed; continuing without it"
  fi
fi

echo "== tests (including the Triton kernel tests, which skip on a Mac)"
python -m pytest -q

echo "== Phase 1: parity with Hugging Face"
python scripts/check_parity.py --device cuda --dtype float32

echo "== Phase 2: KV-cache"
python scripts/bench_kvcache.py --device cuda --dtype "$DTYPE"

echo "== Phase 3: paged attention"
python scripts/bench_paged.py --device cuda --dtype "$DTYPE" --num-prompts 64 --batch-sizes 8 16 32 64

echo "== Phase 4: continuous batching"
python scripts/bench_serving.py --device cuda --dtype "$DTYPE" --rates 4 16 64 --num-requests 200 --max-batch 64

echo "== Phase 5: speculative decoding"
python scripts/bench_speculative.py --device cuda --dtype "$DTYPE"

echo "== Phase 5: quantization"
python scripts/eval_quant.py --device cuda --dtype "$DTYPE"
python scripts/eval_quant.py --device cuda --dtype "$DTYPE" --model Qwen/Qwen2.5-1.5B-Instruct

echo "== Phase 5: Triton kernel"
python scripts/bench_triton.py

echo "== Phase 6: nanoserve vs Hugging Face vs vLLM (same GPU, model and workload)"
python scripts/bench_compare.py --device cuda --dtype "$DTYPE" ${VLLM_PY:+--vllm-python "$VLLM_PY"}

echo "== Phase 6: ARC-Easy accuracy under quantization"
python scripts/eval_accuracy.py --device cuda --dtype "$DTYPE"
python scripts/eval_accuracy.py --device cuda --dtype "$DTYPE" --model Qwen/Qwen2.5-1.5B-Instruct

echo "== report"
python scripts/report.py --device cuda --out results/REPORT_cuda.md

ls -1 results/
