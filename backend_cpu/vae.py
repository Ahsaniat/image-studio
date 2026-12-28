"""FP32 CPU VAE loader for the Bonsai Image 4B checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2


def load_vae(
    model_dir: str | Path, *, dtype: torch.dtype = torch.float32, tiling: bool = True
) -> AutoencoderKLFlux2:
    vae = AutoencoderKLFlux2.from_pretrained(str(Path(model_dir) / "vae"), torch_dtype=dtype)
    vae.eval()
    if tiling and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    return vae
