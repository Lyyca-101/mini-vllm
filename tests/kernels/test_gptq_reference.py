import unittest

import torch

from kernels.quant_gemm import (
    dequantize_gptq_reference,
    w4a16_linear_reference,
)


def pack_q_codes(q_codes: torch.Tensor) -> torch.Tensor:
    K, N = q_codes.shape
    if K % 8 != 0:
        raise ValueError(f"K must be divisible by 8, got K={K}")

    packed = torch.zeros((K // 8, N), dtype=torch.int32)
    for k in range(K):
        packed[k // 8] |= (q_codes[k] & 0xF) << (4 * (k % 8))
    return packed


def pack_raw_zeros(raw_zeros: torch.Tensor) -> torch.Tensor:
    G, N = raw_zeros.shape
    if N % 8 != 0:
        raise ValueError(f"N must be divisible by 8, got N={N}")

    packed = torch.zeros((G, N // 8), dtype=torch.int32)
    for n in range(N):
        packed[:, n // 8] |= (raw_zeros[:, n] & 0xF) << (4 * (n % 8))
    return packed


def dequantize_gptq_slow(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
) -> torch.Tensor:
    K = g_idx.numel()
    _, N = scales.shape
    output = torch.empty((K, N), dtype=torch.float32)

    for k in range(K):
        group = int(g_idx[k].item())
        q_shift = 4 * (k % 8)

        for n in range(N):
            q_word = int(qweight[k // 8, n].item())
            q_code = (q_word >> q_shift) & 0xF

            zero_word = int(qzeros[group, n // 8].item())
            raw_zero = (zero_word >> (4 * (n % 8))) & 0xF
            decoded_zero = raw_zero + 1

            output[k, n] = (
                (q_code - decoded_zero) * float(scales[group, n].item())
            )

    return output


def w4a16_linear_slow(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
) -> torch.Tensor:
    if x.device.type != "cpu":
        raise ValueError("slow oracle is CPU-only")

    weight = dequantize_gptq_slow(qweight, qzeros, scales, g_idx)
    M, K = x.shape
    N = weight.shape[1]
    output = torch.empty((M, N), dtype=torch.float32)

    for m in range(M):
        for n in range(N):
            accumulator = 0.0
            for k in range(K):
                accumulator += (
                    float(x[m, k].item()) * float(weight[k, n].item())
                )
            output[m, n] = accumulator

    return output


class GPTQReferenceTest(unittest.TestCase):
    def test_known_bit_order(self):
        packed_pattern = 0x76543210
        qweight = torch.full((1, 8), packed_pattern, dtype=torch.int32)
        qzeros = torch.tensor([[packed_pattern]], dtype=torch.int32)
        scales = torch.ones((1, 8), dtype=torch.float16)
        g_idx = torch.zeros(8, dtype=torch.int32)

        actual = dequantize_gptq_reference(
            qweight,
            qzeros,
            scales,
            g_idx,
        )
        expected = (
            torch.arange(8)[:, None] - torch.arange(1, 9)[None, :]
        ).to(torch.float32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_raw_zero_15_decodes_to_16(self):
        qweight = torch.zeros((1, 8), dtype=torch.int32)
        qzeros = torch.full((1, 1), -1, dtype=torch.int32)
        scales = torch.ones((1, 8), dtype=torch.float16)
        g_idx = torch.zeros(8, dtype=torch.int32)

        actual = dequantize_gptq_reference(
            qweight,
            qzeros,
            scales,
            g_idx,
        )
        expected = torch.full((8, 8), -16.0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_random_dequant_matches_slow_oracle(self):
        torch.manual_seed(20260724)
        K, N, G = 16, 24, 3
        q_codes = torch.randint(0, 16, (K, N), dtype=torch.int32)
        raw_zeros = torch.randint(0, 16, (G, N), dtype=torch.int32)
        scales = torch.rand((G, N), dtype=torch.float16)
        g_idx = torch.randint(0, G, (K,), dtype=torch.int32)

        qweight = pack_q_codes(q_codes)
        qzeros = pack_raw_zeros(raw_zeros)
        actual = dequantize_gptq_reference(
            qweight,
            qzeros,
            scales,
            g_idx,
        )
        expected = dequantize_gptq_slow(
            qweight,
            qzeros,
            scales,
            g_idx,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_identity_weight_checks_linear_layout(self):
        K = N = 8
        q_codes = (
            torch.full((K, N), 8, dtype=torch.int32)
            + torch.eye(K, dtype=torch.int32)
        )
        raw_zeros = torch.full((1, N), 7, dtype=torch.int32)
        qweight = pack_q_codes(q_codes)
        qzeros = pack_raw_zeros(raw_zeros)
        scales = torch.ones((1, N), dtype=torch.float16)
        g_idx = torch.zeros(K, dtype=torch.int32)
        x = torch.arange(16, dtype=torch.float16).reshape(2, 8)

        actual = w4a16_linear_reference(
            x,
            qweight,
            qzeros,
            scales,
            g_idx,
        )
        torch.testing.assert_close(actual, x.to(torch.float32), rtol=0, atol=0)

    def test_rectangular_linear_matches_slow_oracle(self):
        torch.manual_seed(20260724)
        K, N, G = 16, 24, 3
        q_codes = torch.randint(0, 16, (K, N), dtype=torch.int32)
        raw_zeros = torch.randint(0, 16, (G, N), dtype=torch.int32)
        scales = torch.rand((G, N), dtype=torch.float16)
        g_idx = torch.randint(0, G, (K,), dtype=torch.int32)
        qweight = pack_q_codes(q_codes)
        qzeros = pack_raw_zeros(raw_zeros)

        for activation_dtype in (torch.float16, torch.bfloat16):
            for M in (1, 4, 32):
                with self.subTest(dtype=activation_dtype, M=M):
                    x = torch.randn((M, K), dtype=activation_dtype)
                    actual = w4a16_linear_reference(
                        x,
                        qweight,
                        qzeros,
                        scales,
                        g_idx,
                    )
                    expected = w4a16_linear_slow(
                        x,
                        qweight,
                        qzeros,
                        scales,
                        g_idx,
                    )
                    self.assertEqual(actual.shape, (M, N))
                    self.assertEqual(actual.dtype, torch.float32)
                    torch.testing.assert_close(
                        actual,
                        expected,
                        rtol=1e-5,
                        atol=1e-5,
                    )

    def test_invalid_dequant_inputs_are_rejected(self):
        qweight = torch.zeros((1, 8), dtype=torch.int32)
        qzeros = torch.zeros((1, 1), dtype=torch.int32)
        scales = torch.ones((1, 8), dtype=torch.float16)
        g_idx = torch.zeros(8, dtype=torch.int32)

        bad_g_idx = g_idx.clone()
        bad_g_idx[0] = -1
        with self.assertRaises(ValueError):
            dequantize_gptq_reference(
                qweight,
                qzeros,
                scales,
                bad_g_idx,
            )

        with self.assertRaises(TypeError):
            dequantize_gptq_reference(
                qweight,
                qzeros,
                scales.to(torch.int32),
                g_idx,
            )

    def test_invalid_activation_inputs_are_rejected(self):
        K = N = 8
        qweight = torch.zeros((K // 8, N), dtype=torch.int32)
        qzeros = torch.zeros((1, N // 8), dtype=torch.int32)
        scales = torch.ones((1, N), dtype=torch.float16)
        g_idx = torch.zeros(K, dtype=torch.int32)

        with self.assertRaises(TypeError):
            w4a16_linear_reference(
                torch.ones((1, K), dtype=torch.float32),
                qweight,
                qzeros,
                scales,
                g_idx,
            )

        with self.assertRaises(ValueError):
            w4a16_linear_reference(
                torch.ones(K, dtype=torch.float16),
                qweight,
                qzeros,
                scales,
                g_idx,
            )

        with self.assertRaises(ValueError):
            w4a16_linear_reference(
                torch.ones((1, K + 8), dtype=torch.float16),
                qweight,
                qzeros,
                scales,
                g_idx,
            )


if __name__ == "__main__":
    unittest.main()
