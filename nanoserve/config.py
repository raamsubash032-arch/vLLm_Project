"""Model hyperparameters, read straight from a Hugging Face ``config.json``.

Only the fields a Llama-family decoder needs are kept. Supported ``model_type``s:
``llama`` (Llama 2/3, TinyLlama, SmolLM) and ``qwen2`` (Qwen2 / Qwen2.5), which is
Llama plus a bias on the q/k/v projections.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_MODEL_TYPES = {"llama", "qwen2"}


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    model_type: str = "llama"
    eos_token_ids: list[int] = field(default_factory=list)

    @property
    def num_queries_per_kv(self) -> int:
        """How many query heads share one key/value head (GQA group size)."""
        return self.num_heads // self.num_kv_heads

    @classmethod
    def from_hf_dict(cls, d: dict) -> "ModelConfig":
        model_type = d.get("model_type", "llama")
        if model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(f"unsupported model_type {model_type!r}; expected one of {SUPPORTED_MODEL_TYPES}")

        num_heads = d["num_attention_heads"]
        hidden = d["hidden_size"]

        # Newer transformers versions nest RoPE settings under "rope_parameters".
        rope_params = d.get("rope_parameters") or {}
        rope_theta = d.get("rope_theta", rope_params.get("rope_theta", 10000.0))
        rope_scaling = d.get("rope_scaling")
        if rope_scaling is None and rope_params.get("rope_type", "default") != "default":
            rope_scaling = rope_params
        if rope_scaling is not None and rope_scaling.get("rope_type", rope_scaling.get("type")) == "default":
            rope_scaling = None

        eos = d.get("eos_token_id")
        eos_ids = eos if isinstance(eos, list) else ([eos] if eos is not None else [])

        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=hidden,
            intermediate_size=d["intermediate_size"],
            num_layers=d["num_hidden_layers"],
            num_heads=num_heads,
            num_kv_heads=d.get("num_key_value_heads", num_heads),
            head_dim=d.get("head_dim") or hidden // num_heads,
            max_position_embeddings=d.get("max_position_embeddings", 4096),
            rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            rope_theta=float(rope_theta),
            rope_scaling=rope_scaling,
            # Qwen2 always has q/k/v bias; Llama exposes it as a flag (off for all released models).
            attention_bias=d.get("attention_bias", model_type == "qwen2"),
            tie_word_embeddings=d.get("tie_word_embeddings", False),
            model_type=model_type,
            eos_token_ids=eos_ids,
        )

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> "ModelConfig":
        model_dir = Path(model_dir)
        cfg = cls.from_hf_dict(json.loads((model_dir / "config.json").read_text()))
        # generation_config.json often lists extra stop tokens (e.g. <|im_end|> for chat models).
        gen_path = model_dir / "generation_config.json"
        if gen_path.exists():
            eos = json.loads(gen_path.read_text()).get("eos_token_id")
            extra = eos if isinstance(eos, list) else ([eos] if eos is not None else [])
            cfg.eos_token_ids = sorted(set(cfg.eos_token_ids) | set(extra))
        return cfg
