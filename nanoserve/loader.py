"""Load Hugging Face safetensors checkpoints into our own Transformer.

The checkpoint uses Hugging Face parameter names; our modules use shorter
names. ``hf_to_ours`` is the whole mapping, so it doubles as a map of the model.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from safetensors import safe_open

from nanoserve.config import ModelConfig
from nanoserve.model import RotaryEmbedding, Transformer

_LAYER_MAP = {
    "self_attn.q_proj": "attn.wq",
    "self_attn.k_proj": "attn.wk",
    "self_attn.v_proj": "attn.wv",
    "self_attn.o_proj": "attn.wo",
    "mlp.gate_proj": "mlp.w_gate",
    "mlp.up_proj": "mlp.w_up",
    "mlp.down_proj": "mlp.w_down",
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "mlp_norm",
}
_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)\.(weight|bias)$")


def hf_to_ours(name: str) -> str | None:
    """Map a Hugging Face parameter name to ours; None for tensors we don't use."""
    if name == "model.embed_tokens.weight":
        return "tok_emb.weight"
    if name == "model.norm.weight":
        return "norm.weight"
    if name == "lm_head.weight":
        return "lm_head.weight"
    m = _LAYER_RE.match(name)
    if m:
        layer, module, kind = m.groups()
        if module in _LAYER_MAP:
            return f"layers.{layer}.{_LAYER_MAP[module]}.{kind}"
    if name.endswith("rotary_emb.inv_freq"):  # some old checkpoints store this; we recompute it
        return None
    raise KeyError(f"don't know where to put checkpoint tensor {name!r}")


def resolve_model_dir(name_or_path: str) -> Path:
    """Accept a local directory or a Hugging Face repo id (downloaded and cached)."""
    p = Path(name_or_path)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors", "*.txt"]))


def load_model(
    name_or_path: str,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    max_positions: int | None = 8192,
) -> tuple[Transformer, ModelConfig, Path]:
    model_dir = resolve_model_dir(name_or_path)
    cfg = ModelConfig.from_pretrained(model_dir)

    n_pos = min(max_positions or cfg.max_position_embeddings, cfg.max_position_embeddings)
    # Build on the "meta" device so no memory is spent on random weights we're about to overwrite.
    with torch.device("meta"):
        model = Transformer(cfg, max_positions=n_pos)
    model = model.to_empty(device=device).to(dtype)
    if cfg.tie_word_embeddings:  # to_empty() can untie shared parameters; tie them again
        model.lm_head.weight = model.tok_emb.weight
    # RoPE tables are buffers, not checkpoint tensors: rebuild them for real, kept in float32.
    model.rope = RotaryEmbedding(cfg, n_pos).to(device)

    params = dict(model.named_parameters(remove_duplicate=False))
    loaded: set[str] = set()
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {model_dir}")
    for f in files:
        with safe_open(f, framework="pt", device="cpu") as st:
            for hf_name in st.keys():
                ours = hf_to_ours(hf_name)
                if ours is None:
                    continue
                if ours == "lm_head.weight" and cfg.tie_word_embeddings:
                    continue  # tied: lm_head shares the embedding matrix
                t = st.get_tensor(hf_name)
                p = params[ours]
                if p.shape != t.shape:
                    raise ValueError(f"{hf_name}: checkpoint {tuple(t.shape)} vs model {tuple(p.shape)}")
                with torch.no_grad():
                    p.copy_(t.to(dtype))
                loaded.add(ours)

    if cfg.tie_word_embeddings:
        loaded.add("lm_head.weight")
    missing = set(params) - loaded
    if missing:
        raise ValueError(f"checkpoint is missing {len(missing)} tensors, e.g. {sorted(missing)[:5]}")

    model.eval()
    return model, cfg, model_dir
