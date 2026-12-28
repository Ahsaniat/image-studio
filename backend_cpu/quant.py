"""On-the-fly dequantization for MLX-packed affine weights.

The MLX checkpoint stores 2-bit ternary transformer weights and 4-bit Qwen3
text-encoder weights as uint32 words with BF16 group-wise scales and biases.
Nothing in this module caches a dequantized weight: each forward pass unpacks
one output-row chunk, multiplies, and lets the chunk go. That keeps the
resident footprint at the packed size (1.4 GB transformer, 2.3 GB text
encoder) instead of the FP16/FP32 size.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _unpack_codes(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack uint32 words to float32 codes, least-significant slot first.

    Views the uint32 words as bytes so the bit extraction stays in uint8:
    one byte holds two 4-bit codes or four 2-bit codes. This avoids the large
    int64 intermediates of a per-word shift and is noticeably faster on CPU.
    """
    bytes_ = packed.view(torch.uint8)
    if bits == 4:
        lo = (bytes_ & 0x0F).to(torch.float32)
        hi = (bytes_ >> 4).to(torch.float32)
        return torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], -1)
    if bits == 2:
        c0 = (bytes_ & 0x03).to(torch.float32)
        c1 = ((bytes_ >> 2) & 0x03).to(torch.float32)
        c2 = ((bytes_ >> 4) & 0x03).to(torch.float32)
        c3 = ((bytes_ >> 6) & 0x03).to(torch.float32)
        return torch.stack((c0, c1, c2, c3), dim=-1).reshape(packed.shape[0], -1)
    raise ValueError(f"unsupported bit width: {bits}")


def dequant_affine(
    packed: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the dense weight for one row chunk.

    w[row, col] = code[row, col] * scale[row, group] + bias[row, group]
    """
    out_features, words = packed.shape
    in_features = words * (32 // bits)
    if scales.shape[1] * group_size != in_features:
        raise ValueError(
            f"shape mismatch: packed {tuple(packed.shape)} gives {in_features} inputs, "
            f"scales {tuple(scales.shape)} with group {group_size} gives {scales.shape[1] * group_size}"
        )
    codes = _unpack_codes(packed, bits)
    s = scales.to(torch.float32).unsqueeze(-1)
    b = biases.to(torch.float32).unsqueeze(-1)
    dense = codes.view(out_features, -1, group_size) * s + b
    return dense.reshape(out_features, in_features).to(dtype)


class TernaryLinear(nn.Module):
    """Linear layer backed by MLX 2-bit ternary weights and on-the-fly dequant."""

    def __init__(
        self,
        packed: torch.Tensor,
        scales: torch.Tensor,
        biases: torch.Tensor,
        *,
        group_size: int = 128,
        chunk: int = 2048,
    ) -> None:
        super().__init__()
        self.out_features = int(packed.shape[0])
        self.in_features = int(packed.shape[1] * 16)
        self.group_size = group_size
        self.chunk = chunk
        self.register_buffer("weight_packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("biases", biases)
        # Some diffusers code paths probe linear modules for a dense `.weight`.
        self.weight = None
        self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        for start in range(0, self.out_features, self.chunk):
            end = min(start + self.chunk, self.out_features)
            w = dequant_affine(
                self.weight_packed[start:end],
                self.scales[start:end],
                self.biases[start:end],
                bits=2,
                group_size=self.group_size,
                dtype=x.dtype,
            )
            outs.append(F.linear(x, w))
        return torch.cat(outs, dim=-1) if len(outs) > 1 else outs[0]


class QuantLinear4Bit(nn.Module):
    """Linear layer backed by MLX 4-bit affine weights and on-the-fly dequant."""

    def __init__(
        self,
        packed: torch.Tensor,
        scales: torch.Tensor,
        biases: torch.Tensor,
        *,
        group_size: int = 64,
        chunk: int = 2048,
    ) -> None:
        super().__init__()
        self.out_features = int(packed.shape[0])
        self.in_features = int(packed.shape[1] * 8)
        self.group_size = group_size
        self.chunk = chunk
        self.register_buffer("weight_packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("biases", biases)
        self.weight = None
        self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        for start in range(0, self.out_features, self.chunk):
            end = min(start + self.chunk, self.out_features)
            w = dequant_affine(
                self.weight_packed[start:end],
                self.scales[start:end],
                self.biases[start:end],
                bits=4,
                group_size=self.group_size,
                dtype=x.dtype,
            )
            outs.append(F.linear(x, w))
        return torch.cat(outs, dim=-1) if len(outs) > 1 else outs[0]


class QuantEmbedding4Bit(nn.Module):
    """Embedding table backed by MLX 4-bit affine weights.

    Only the rows named by input_ids are dequantized, so a 151k-row table
    never becomes a dense 1.5 GB tensor.
    """

    def __init__(
        self,
        packed: torch.Tensor,
        scales: torch.Tensor,
        biases: torch.Tensor,
        *,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(packed.shape[0])
        self.embedding_dim = int(packed.shape[1] * 8)
        self.group_size = group_size
        self.register_buffer("weight_packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("biases", biases)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids = input_ids.reshape(-1)
        packed = self.weight_packed[ids]
        scales = self.scales[ids]
        biases = self.biases[ids]
        dense = dequant_affine(
            packed, scales, biases, bits=4, group_size=self.group_size, dtype=torch.float32
        )
        return dense.reshape(*input_ids.shape, self.embedding_dim)
