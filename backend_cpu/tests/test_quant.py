from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from backend_cpu.quant import (
    QuantEmbedding4Bit,
    QuantLinear4Bit,
    TernaryLinear,
    _unpack_codes,
    dequant_affine,
)


class UnpackTests(unittest.TestCase):
    def test_2bit_lsb_first(self) -> None:
        # Bytes: 0b11100100 -> 0,1,2,3 ; 0b00011011 -> 3,2,1,0 ; two zero bytes.
        raw = torch.tensor([[0b11100100, 0b00011011, 0, 0]], dtype=torch.uint8)
        packed = raw.contiguous().view(torch.uint32)
        codes = _unpack_codes(packed, bits=2)
        self.assertEqual(codes.shape, (1, 16))
        self.assertEqual(
            codes[0].tolist(),
            [0, 1, 2, 3, 3, 2, 1, 0] + [0] * 8,
        )

    def test_4bit_low_nibble_first(self) -> None:
        raw = torch.tensor([[0xAB, 0xCD, 0x01, 0x10]], dtype=torch.uint8)
        packed = raw.contiguous().view(torch.uint32)
        codes = _unpack_codes(packed, bits=4)
        self.assertEqual(codes.shape, (1, 8))
        self.assertEqual(codes[0].tolist(), [11, 10, 13, 12, 1, 0, 0, 1])


class DequantTests(unittest.TestCase):
    def test_affine_formula(self) -> None:
        # One row, 16 inputs, group_size 8 -> 2 groups; 2-bit codes 0,1,2,3,...
        codes = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 3, 2, 1, 0, 3, 2, 1, 0]], dtype=torch.uint8)
        c = codes.view(1, 4, 4)
        raw = (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).contiguous()
        packed = raw.view(torch.uint32)
        scales = torch.tensor([[0.5, -0.25]], dtype=torch.float32)
        biases = torch.tensor([[-0.5, 0.25]], dtype=torch.float32)
        dense = dequant_affine(packed, scales, biases, bits=2, group_size=8)
        expected = torch.cat(
            [
                codes[0, :8].float() * 0.5 - 0.5,
                codes[0, 8:].float() * -0.25 + 0.25,
            ]
        ).unsqueeze(0)
        self.assertTrue(torch.equal(dense, expected))

    def test_ternary_linear_matches_dense(self) -> None:
        torch.manual_seed(0)
        out_f, in_f, group = 24, 64, 32
        codes = torch.randint(0, 3, (out_f, in_f), dtype=torch.uint8)
        c = codes.view(out_f, in_f // 4, 4)
        raw = (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).contiguous()
        packed = raw.view(torch.uint32)
        scales = (torch.rand(out_f, in_f // group, dtype=torch.bfloat16) * 0.05 + 0.01)
        biases = -scales
        x = torch.randn(2, 5, in_f)
        layer = TernaryLinear(packed, scales, biases, group_size=group, chunk=7)
        dense = dequant_affine(packed, scales, biases, bits=2, group_size=group)
        self.assertTrue(torch.allclose(layer(x), F.linear(x, dense), atol=1e-5, rtol=1e-5))

    def test_4bit_linear_and_embedding(self) -> None:
        torch.manual_seed(1)
        vocab, dim, group = 32, 128, 64
        codes = torch.randint(0, 16, (vocab, dim), dtype=torch.uint8)
        c = codes.view(vocab, dim // 2, 2)
        raw = (c[..., 0] | (c[..., 1] << 4)).contiguous()
        packed = raw.view(torch.uint32)
        scales = torch.rand(vocab, dim // group, dtype=torch.bfloat16) * 0.1
        biases = torch.randn(vocab, dim // group, dtype=torch.bfloat16) * 0.1
        emb = QuantEmbedding4Bit(packed, scales, biases, group_size=group)
        ids = torch.tensor([[0, 3, 3, 31]])
        out = emb(ids)
        dense = dequant_affine(packed, scales, biases, bits=4, group_size=group)
        self.assertTrue(torch.allclose(out, dense[ids], atol=1e-6))

        lin = QuantLinear4Bit(packed, scales, biases, group_size=group, chunk=5)
        x = torch.randn(2, 3, dim)
        self.assertTrue(torch.allclose(lin(x), F.linear(x, dense), atol=1e-5, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
