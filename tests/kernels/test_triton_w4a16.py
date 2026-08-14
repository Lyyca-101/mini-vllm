import unittest

import torch

from kernels.quant_gemm.gptq_reference import w4a16_linear_reference

try:
    from kernels.quant_gemm.triton_w4a16 import w4a16_gptq_triton
except ImportError:
    w4a16_gptq_triton = None


def pack_q_codes(q_codes: torch.Tensor) -> torch.Tensor:
    K, N = q_codes.shape
    packed = torch.zeros((K // 8, N), dtype=torch.int32)
    for k in range(K):
        packed[k // 8] |= (q_codes[k] & 0xF) << (4 * (k % 8))
    return packed


def pack_raw_zeros(raw_zeros: torch.Tensor) -> torch.Tensor:
    G, N = raw_zeros.shape
    packed = torch.zeros((G, N // 8), dtype=torch.int32)
    for n in range(N):
        packed[:, n // 8] |= (raw_zeros[:, n] & 0xF) << (4 * (n % 8))
    return packed


@unittest.skipUnless(
    torch.cuda.is_available() and w4a16_gptq_triton is not None,
    "CUDA and Triton are required",
)
class TritonW4A16Test(unittest.TestCase):
    def _run_case(self, M, K, N, group_size, seed):
        torch.manual_seed(seed)
        G = K // group_size
        q_codes = torch.randint(0, 16, (K, N), dtype=torch.int32)
        raw_zeros = torch.randint(0, 16, (G, N), dtype=torch.int32)
        qweight = pack_q_codes(q_codes).cuda()
        qzeros = pack_raw_zeros(raw_zeros).cuda()
        scales = (torch.rand((G, N), dtype=torch.float16) * 0.02).cuda()
        g_idx = (
            torch.arange(K, dtype=torch.int32, device="cuda") // group_size
        )
        x = torch.randn((M, K), dtype=torch.float16, device="cuda")

        expected = w4a16_linear_reference(
            x,
            qweight,
            qzeros,
            scales,
            g_idx,
        )
        actual = w4a16_gptq_triton(
            x,
            qweight,
            qzeros,
            scales,
            g_idx,
        )
        error = (actual - expected).abs()
        print(
            f"M={M} K={K} N={N}: "
            f"max_error={error.max().item():.6f}, "
            f"mean_error={error.mean().item():.6f}"
        )
        self.assertEqual(actual.shape, (M, N))
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_small_and_rectangular_shapes(self):
        for case in (
            (1, 128, 128),
            (4, 256, 384),
            (16, 256, 128),
        ):
            with self.subTest(shape=case):
                self._run_case(*case, group_size=128, seed=20260724)

    def test_real_qwen3_shapes(self):
        for M, K, N in (
            (1, 768, 2048),
            (1, 2048, 4096),
            (4, 2048, 768),
        ):
            with self.subTest(M=M, K=K, N=N):
                self._run_case(M, K, N, group_size=128, seed=20260725)

    def test_non_monotonic_g_idx(self):
        K, N, G = 128, 128, 2
        torch.manual_seed(20260726)
        q_codes = torch.randint(0, 16, (K, N), dtype=torch.int32)
        raw_zeros = torch.randint(0, 16, (G, N), dtype=torch.int32)
        qweight = pack_q_codes(q_codes).cuda()
        qzeros = pack_raw_zeros(raw_zeros).cuda()
        scales = torch.rand((G, N), dtype=torch.float16, device="cuda")
        g_idx = (torch.arange(K, device="cuda", dtype=torch.int32) % G)
        x = torch.randn((2, K), dtype=torch.float16, device="cuda")

        expected = w4a16_linear_reference(
            x, qweight, qzeros, scales, g_idx
        )
        actual = w4a16_gptq_triton(
            x, qweight, qzeros, scales, g_idx
        )
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_cpu_input_is_rejected(self):
        x = torch.zeros((1, 128), dtype=torch.float16)
        qweight = torch.zeros((16, 128), dtype=torch.int32)
        qzeros = torch.zeros((1, 16), dtype=torch.int32)
        scales = torch.ones((1, 128), dtype=torch.float16)
        g_idx = torch.zeros(128, dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            w4a16_gptq_triton(x, qweight, qzeros, scales, g_idx)


if __name__ == "__main__":
    unittest.main()
