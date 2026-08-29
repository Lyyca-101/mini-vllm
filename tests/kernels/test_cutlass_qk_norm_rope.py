import unittest

import torch

from kernels.attention import (
    cutlass_qk_norm_rope,
    qk_norm_rope_reference,
)
from nanovllm.layers.rotary_embedding import RotaryEmbedding


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA and the compiled CuTe kernel are required",
)
class CutlassQKNormRoPETest(unittest.TestCase):
    def _run_case(self, num_tokens, seed):
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)
        qkv = torch.randn(
            (num_tokens, 5120),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        query_flat, key_flat, _ = qkv.split((4096, 512, 512), dim=-1)
        query = query_flat.view(num_tokens, 32, 128)
        key = key_flat.view(num_tokens, 4, 128)
        query_weight = torch.randn(
            128,
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        key_weight = torch.randn(
            128,
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        positions = torch.randint(
            4096,
            (num_tokens,),
            dtype=torch.int64,
            device="cuda",
            generator=generator,
        )
        rotary = RotaryEmbedding(128, 128, 4096, 1_000_000.0).cuda()

        expected_query, expected_key = qk_norm_rope_reference(
            query,
            key,
            query_weight,
            key_weight,
            positions,
            rotary.cos_sin_cache,
        )
        actual_query, actual_key = cutlass_qk_norm_rope(
            query,
            key,
            query_weight,
            key_weight,
            positions,
            rotary.cos_sin_cache,
        )
        torch.cuda.synchronize()

        query_error = (actual_query.float() - expected_query.float()).abs()
        key_error = (actual_key.float() - expected_key.float()).abs()
        print(
            f"T={num_tokens}: q_max={query_error.max().item():.6f}, "
            f"k_max={key_error.max().item():.6f}"
        )
        self.assertEqual(actual_query.shape, query.shape)
        self.assertEqual(actual_key.shape, key.shape)
        self.assertTrue(actual_query.is_contiguous())
        self.assertTrue(actual_key.is_contiguous())
        torch.testing.assert_close(
            actual_query,
            expected_query,
            atol=2e-3,
            rtol=2e-3,
        )
        torch.testing.assert_close(
            actual_key,
            expected_key,
            atol=2e-3,
            rtol=2e-3,
        )

    def test_decode_single_token(self):
        self._run_case(1, 20260905)

    def test_non_power_of_two_tokens(self):
        self._run_case(17, 20260906)

    def test_prefill_tokens(self):
        self._run_case(128, 20260907)

    def test_cuda_graph_capture_and_replay(self):
        query = torch.randn(
            (1, 32, 128), dtype=torch.float16, device="cuda"
        )
        key = torch.randn(
            (1, 4, 128), dtype=torch.float16, device="cuda"
        )
        query_weight = torch.ones(128, dtype=torch.float16, device="cuda")
        key_weight = torch.ones(128, dtype=torch.float16, device="cuda")
        positions = torch.zeros(1, dtype=torch.int64, device="cuda")
        rotary = RotaryEmbedding(128, 128, 16, 1_000_000.0).cuda()
        cutlass_qk_norm_rope(
            query,
            key,
            query_weight,
            key_weight,
            positions,
            rotary.cos_sin_cache,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual_query, actual_key = cutlass_qk_norm_rope(
                query,
                key,
                query_weight,
                key_weight,
                positions,
                rotary.cos_sin_cache,
            )
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(actual_query.shape, query.shape)
        self.assertEqual(actual_key.shape, key.shape)

    def test_cpu_input_is_rejected(self):
        query = torch.zeros((1, 32, 128), dtype=torch.float16)
        key = torch.zeros((1, 4, 128), dtype=torch.float16)
        weight = torch.ones(128, dtype=torch.float16)
        positions = torch.zeros(1, dtype=torch.int64)
        cache = torch.ones((1, 1, 128), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            cutlass_qk_norm_rope(
                query,
                key,
                weight,
                weight,
                positions,
                cache,
            )

    def test_contract_errors_are_clear(self):
        query = torch.zeros((1, 32, 128), dtype=torch.float16, device="cuda")
        key = torch.zeros((1, 4, 128), dtype=torch.float16, device="cuda")
        weight = torch.ones(128, dtype=torch.float16, device="cuda")
        positions = torch.zeros(1, dtype=torch.int64, device="cuda")
        cache = torch.ones((1, 1, 128), dtype=torch.float32, device="cuda")
        with self.assertRaisesRegex(TypeError, "float16"):
            cutlass_qk_norm_rope(
                query.float(), key, weight, weight, positions, cache
            )
        with self.assertRaisesRegex(TypeError, "int64"):
            cutlass_qk_norm_rope(
                query, key, weight, weight, positions.int(), cache
            )
        with self.assertRaisesRegex(ValueError, "capacity"):
            cutlass_qk_norm_rope(
                query, key, weight, weight, positions + 1, cache
            )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            cutlass_qk_norm_rope(
                query, key, weight, weight, positions - 1, cache
            )
        with self.assertRaisesRegex(ValueError, "same positive token count"):
            cutlass_qk_norm_rope(
                query.expand(2, -1, -1),
                key,
                weight,
                weight,
                positions,
                cache,
            )


if __name__ == "__main__":
    unittest.main()
