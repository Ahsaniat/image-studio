from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from transformers.masking_utils import create_causal_mask

    from backend_cpu.text_encoder import _load_config

    HAVE_DEPS = True
except Exception:  # pragma: no cover - optional heavy deps
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "torch/transformers not installed")
class TextEncoderConfigTests(unittest.TestCase):
    def test_causal_mask_is_built(self) -> None:
        # Regression: a Qwen3Config built from a raw dict left
        # _attn_implementation unset, create_causal_mask returned None and the
        # decoder ran bidirectional attention over padding tokens.
        with tempfile.TemporaryDirectory() as td:
            Path(td, "config.json").write_text(
                json.dumps(
                    {
                        "hidden_size": 16,
                        "intermediate_size": 32,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 2,
                        "num_key_value_heads": 1,
                        "head_dim": 8,
                        "vocab_size": 32,
                    }
                )
            )
            cfg = _load_config(Path(td))
        self.assertEqual(cfg._attn_implementation, "sdpa")
        hidden = torch.zeros(1, 4, 16)
        mask = torch.tensor([[1, 1, 0, 0]])
        pos = torch.arange(4).unsqueeze(0)
        causal = create_causal_mask(
            config=cfg, inputs_embeds=hidden, attention_mask=mask, cache=None, position_ids=pos
        )
        self.assertIsNotNone(causal)
        self.assertEqual(tuple(causal.shape), (1, 1, 4, 4))


if __name__ == "__main__":
    unittest.main()
