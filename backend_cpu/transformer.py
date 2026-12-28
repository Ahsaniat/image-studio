"""Load the MLX-packed ternary Flux2 transformer without materializing FP16 weights.

The checkpoint stores 100 quantized linear layers as uint32 ternary words plus
BF16 group scales/biases. We build the diffusers module on the meta device,
replace those linears with TernaryLinear modules that hold the packed words,
and assign only the small set of non-quantized BF16 tensors.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from diffusers import Flux2Transformer2DModel

from backend_cpu.quant import TernaryLinear


def load_ternary_transformer(
    model_dir: str | Path, *, dtype: torch.dtype = torch.float32
) -> tuple[Flux2Transformer2DModel, Any]:
    tdir = Path(model_dir) / "transformer-packed-mflux"
    cfg = json.loads((tdir / "config.json").read_text())
    qcfg = json.loads((tdir / "quantization_config.json").read_text())
    quantized_modules = set(qcfg["quantized_modules"])
    group_size = int(qcfg.get("group_size", 128))

    with torch.device("meta"):
        model = Flux2Transformer2DModel.from_config(cfg)

    handle = safe_open(
        str(tdir / "diffusion_pytorch_model.safetensors"),
        framework="pt",
        device="cpu",
    )

    for fqn in sorted(quantized_modules):
        parent_fqn, _, child = fqn.rpartition(".")
        parent = model.get_submodule(parent_fqn) if parent_fqn else model
        linear = getattr(parent, child)
        packed = handle.get_tensor(fqn + ".weight")
        scales = handle.get_tensor(fqn + ".scales")
        biases = handle.get_tensor(fqn + ".biases")
        replacement = TernaryLinear(packed, scales, biases, group_size=group_size)
        if (
            replacement.in_features != linear.in_features
            or replacement.out_features != linear.out_features
        ):
            raise RuntimeError(
                f"{fqn}: checkpoint linear is {replacement.out_features}x{replacement.in_features}, "
                f"model expects {linear.out_features}x{linear.in_features}"
            )
        setattr(parent, child, replacement)

    non_quantized: dict[str, torch.Tensor] = {}
    for key in handle.keys():
        if key == "__metadata__":
            continue
        if any(key.startswith(mod + ".") for mod in quantized_modules):
            continue
        non_quantized[key] = handle.get_tensor(key).to(dtype)

    missing, unexpected = model.load_state_dict(non_quantized, strict=False, assign=True)
    if unexpected:
        raise RuntimeError(f"unexpected transformer keys: {unexpected[:8]}")
    # The only missing keys should be the packed buffers on TernaryLinear,
    # which were populated above and are not part of load_state_dict.
    bad_missing = [k for k in missing if not k.endswith((".weight_packed", ".scales", ".biases"))]
    if bad_missing:
        raise RuntimeError(f"missing transformer keys: {bad_missing[:8]}")

    model._inference_dtype = dtype  # type: ignore[attr-defined]
    model.eval()
    return model, handle
