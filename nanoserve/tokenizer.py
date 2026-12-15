"""Tokenizer + chat template, using the `tokenizers` library (not `transformers`).

Chat models expect their own prompt format (Qwen uses ChatML:
``<|im_start|>user\\n...<|im_end|>``). The format ships as a Jinja template in
``tokenizer_config.json``; we render it the same way Hugging Face does.
"""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer as _HFTokenizer


class Tokenizer:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self._tok = _HFTokenizer.from_file(str(model_dir / "tokenizer.json"))
        cfg_path = model_dir / "tokenizer_config.json"
        self.config = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        self.chat_template = self.config.get("chat_template")
        self.bos_token = _token_str(self.config.get("bos_token"))
        self.eos_token = _token_str(self.config.get("eos_token"))
        # Llama-style tokenizers prepend BOS through their post-processor; ChatML ones don't.

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        if not self.chat_template:
            # Base models have no template: just join the contents.
            return "\n".join(m["content"] for m in messages)
        from jinja2 import TemplateError
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(msg):
            raise TemplateError(msg)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols"])
        env.globals["raise_exception"] = raise_exception
        return env.from_string(self.chat_template).render(
            messages=messages, add_generation_prompt=add_generation_prompt,
            bos_token=self.bos_token or "", eos_token=self.eos_token or "",
        )

    def encode_chat(self, messages: list[dict]) -> list[int]:
        # The template already contains any special tokens it wants.
        return self.encode(self.apply_chat_template(messages), add_special_tokens=False)


class IncrementalDecoder:
    """Turns a growing list of token ids into text deltas for streaming.

    One token isn't always one piece of text: a multi-byte character (an emoji,
    CJK) can span several byte-level tokens. Decoding a partial character gives
    U+FFFD, so we hold output back until the character is complete.
    """

    def __init__(self, tokenizer: Tokenizer):
        self.tok = tokenizer
        self.ids: list[int] = []
        self.emitted = ""

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta = text[len(self.emitted):]
        self.emitted = text
        return delta


def _token_str(t) -> str | None:
    if isinstance(t, dict):  # older configs store AddedToken objects as dicts
        return t.get("content")
    return t
