"""Streaming Qwen3-4B text encoder for the Bonsai Image 4B MLX checkpoint.

Stage 1 of the CPU pipeline. The 4-bit checkpoint is 2.26 GB on disk; this
encoder never materializes it. It memory-maps the safetensors file, builds one
Qwen3 decoder layer at a time with QuantLinear4Bit projections, runs it, and
frees it before loading the next. Peak RSS is roughly one layer (~100 MB)
plus the token embeddings for the active prompt.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3Config
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3RotaryEmbedding,
)

from backend_cpu.quant import QuantEmbedding4Bit, QuantLinear4Bit

# Same hidden-state tuple indices used by backend_gpu/diffusion_klein.py.
KLEIN_OUTPUT_LAYERS = (9, 18, 27)


def _load_config(te_dir: Path) -> Qwen3Config:
    raw = json.loads((te_dir / "config.json").read_text())
    skip = {"quantization", "quantization_config", "torch_dtype", "transformers_version", "architectures"}
    cfg = Qwen3Config(**{k: v for k, v in raw.items() if k not in skip})
    # A config built from a raw dict leaves _attn_implementation unset, and
    # transformers' create_causal_mask then returns None. Without a mask the
    # decoder layers run bidirectional full attention over pad tokens, which
    # corrupts the prompt embeddings. Pin the eager/SDPA path explicitly.
    cfg._attn_implementation = "sdpa"
    return cfg


class Qwen3StreamingEncoder:
    def __init__(self, model_dir: str | Path, *, dtype: torch.dtype = torch.float32) -> None:
        self.model_dir = Path(model_dir)
        self.te_dir = self.model_dir / "text_encoder-mlx-4bit"
        self.safetensors_path = self.te_dir / "model.safetensors"
        self.config = _load_config(self.te_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir / "tokenizer"))
        self.rotary_emb = Qwen3RotaryEmbedding(self.config)
        self.dtype = dtype

    def _linear(self, f: Any, prefix: str, *, group_size: int = 64) -> QuantLinear4Bit:
        packed = f.get_tensor(prefix + ".weight")
        scales = f.get_tensor(prefix + ".scales")
        biases = f.get_tensor(prefix + ".biases")
        return QuantLinear4Bit(packed, scales, biases, group_size=group_size)

    def _layer(self, f: Any, index: int) -> Qwen3DecoderLayer:
        with torch.device("meta"):
            layer = Qwen3DecoderLayer(self.config, layer_idx=index)
        p = f"model.layers.{index}"
        attn = layer.self_attn
        attn.q_proj = self._linear(f, p + ".self_attn.q_proj")
        attn.k_proj = self._linear(f, p + ".self_attn.k_proj")
        attn.v_proj = self._linear(f, p + ".self_attn.v_proj")
        attn.o_proj = self._linear(f, p + ".self_attn.o_proj")
        layer.mlp.gate_proj = self._linear(f, p + ".mlp.gate_proj")
        layer.mlp.up_proj = self._linear(f, p + ".mlp.up_proj")
        layer.mlp.down_proj = self._linear(f, p + ".mlp.down_proj")
        norms = {
            "input_layernorm.weight": f.get_tensor(p + ".input_layernorm.weight").to(self.dtype),
            "post_attention_layernorm.weight": f.get_tensor(p + ".post_attention_layernorm.weight").to(self.dtype),
            "self_attn.q_norm.weight": f.get_tensor(p + ".self_attn.q_norm.weight").to(self.dtype),
            "self_attn.k_norm.weight": f.get_tensor(p + ".self_attn.k_norm.weight").to(self.dtype),
        }
        layer.load_state_dict(norms, strict=False, assign=True)
        return layer

    @torch.no_grad()
    def encode(self, prompt: str, *, max_sequence_length: int = 512, trim: bool = True) -> torch.Tensor:
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if trim:
            # CPU mode: run only the real prompt tokens. Pad tokens add no
            # evidence and cost linear work in both encoder and transformer.
            inputs = self.tokenizer(
                text, return_tensors="pt", padding=False, truncation=True, max_length=max_sequence_length
            )
        else:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_sequence_length,
            )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        with safe_open(str(self.safetensors_path), framework="pt", device="cpu") as f:
            embed = QuantEmbedding4Bit(
                f.get_tensor("model.embed_tokens.weight"),
                f.get_tensor("model.embed_tokens.scales"),
                f.get_tensor("model.embed_tokens.biases"),
            )
            hidden_states = embed(input_ids)
            del embed
            gc.collect()

            position_ids = torch.arange(hidden_states.shape[1], dtype=torch.long).unsqueeze(0)
            position_embeddings = self.rotary_emb(hidden_states, position_ids)
            causal_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                cache=None,
                position_ids=position_ids,
            )

            captured: dict[int, torch.Tensor] = {}
            for index in range(self.config.num_hidden_layers):
                layer = self._layer(f, index)
                hidden_states = layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    cache=None,
                    use_cache=False,
                )
                if index + 1 in KLEIN_OUTPUT_LAYERS:
                    captured[index + 1] = hidden_states.clone()
                del layer
                gc.collect()

        out = torch.stack([captured[k] for k in KLEIN_OUTPUT_LAYERS], dim=1)
        batch_size, num_channels, seq_len, hidden_dim = out.shape
        return out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)
