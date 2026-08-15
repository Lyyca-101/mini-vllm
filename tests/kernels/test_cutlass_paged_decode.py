import unittest
from types import SimpleNamespace

import torch

from kernels.attention import paged_decode_attention_reference
from nanovllm.layers.attention import Attention

try:
    from kernels.attention.cutlass_paged_decode_loader import (
        paged_decode_attention_cutlass,
    )
except Exception:
    paged_decode_attention_cutlass = None


def make_cuda_case(
    context_lens,
    block_size,
    seed,
    num_q_heads=32,
    num_kv_heads=4,
    head_dim=128,
):
    torch.manual_seed(seed)
    blocks_per_seq = [
        (context_len + block_size - 1) // block_size
        for context_len in context_lens
    ]
    batch = len(context_lens)
    num_blocks = sum(blocks_per_seq) + 4
    max_blocks = max(blocks_per_seq)
    permutation = torch.randperm(num_blocks)

    block_tables = torch.full((batch, max_blocks), -1, dtype=torch.int32)
    offset = 0
    for batch_idx, count in enumerate(blocks_per_seq):
        block_tables[batch_idx, :count] = permutation[offset : offset + count]
        offset += count

    query = torch.randn(
        (batch, num_q_heads, head_dim),
        dtype=torch.float16,
        device="cuda",
    )
    key_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim),
        dtype=torch.float16,
        device="cuda",
    )
    value_cache = torch.randn_like(key_cache)
    return (
        query,
        key_cache,
        value_cache,
        block_tables.cuda(),
        torch.tensor(context_lens, dtype=torch.int32, device="cuda"),
    )


@unittest.skipUnless(
    torch.cuda.is_available() and paged_decode_attention_cutlass is not None,
    "CUDA and the compiled CuTe kernel are required",
)
class CutlassPagedDecodeAttentionTest(unittest.TestCase):
    def _run_case(
        self,
        context_lens,
        block_size,
        seed,
        num_q_heads=32,
        num_kv_heads=4,
    ):
        inputs = make_cuda_case(
            context_lens,
            block_size,
            seed,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
        )
        expected = paged_decode_attention_reference(*inputs)
        actual = paged_decode_attention_cutlass(*inputs)
        error = (actual.to(torch.float32) - expected).abs()
        print(
            f"block_size={block_size} context_lens={context_lens}: "
            f"max_error={error.max().item():.6f}, "
            f"mean_error={error.mean().item():.6f}"
        )
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, torch.float16)
        torch.testing.assert_close(
            actual.to(torch.float32),
            expected,
            rtol=2e-2,
            atol=2e-2,
        )

    def test_block_size_16_boundaries(self):
        self._run_case([1, 15, 16, 17], block_size=16, seed=20260815)

    def test_engine_block_size_256_boundaries(self):
        self._run_case([1, 255, 256, 257], block_size=256, seed=20260816)

    def test_qwen3_context_lengths(self):
        self._run_case([128, 512, 2048], block_size=256, seed=20260817)

    def test_long_context_8192(self):
        self._run_case([8192], block_size=256, seed=20260819)

    def test_attention_layer_cutlass_route(self):
        inputs = make_cuda_case(
            [512, 2048],
            block_size=256,
            seed=20260824,
            num_q_heads=16,
            num_kv_heads=8,
        )
        query, key_cache, value_cache, block_tables, context_lens = inputs
        attention = Attention(16, 128, 128 ** -0.5, 8)
        attention.decode_attention_backend = "cutlass"
        context = SimpleNamespace(
            block_tables=block_tables,
            context_lens=context_lens,
        )
        expected = paged_decode_attention_reference(*inputs)
        actual = attention.decode(
            query, key_cache, value_cache, context
        )
        torch.testing.assert_close(
            actual.to(torch.float32), expected, rtol=2e-2, atol=2e-2
        )

    def test_shared_prefix_block(self):
        inputs = list(
            make_cuda_case([300, 400], block_size=256, seed=20260818)
        )
        inputs[3][1, 0] = inputs[3][0, 0]
        expected = paged_decode_attention_reference(*inputs)
        actual = paged_decode_attention_cutlass(*inputs)
        torch.testing.assert_close(
            actual.to(torch.float32),
            expected,
            rtol=2e-2,
            atol=2e-2,
        )

    def test_qwen3_ratio_two_uses_generic_fallback(self):
        self._run_case(
            [512, 2048],
            block_size=256,
            seed=20260823,
            num_q_heads=16,
            num_kv_heads=8,
        )

    def test_non_qwen_gqa_ratio_uses_fallback(self):
        inputs = make_cuda_case(
            [512],
            block_size=256,
            seed=20260821,
            num_q_heads=12,
            num_kv_heads=3,
        )
        expected = paged_decode_attention_reference(*inputs)
        actual = paged_decode_attention_cutlass(*inputs)
        torch.testing.assert_close(
            actual.to(torch.float32), expected, rtol=2e-2, atol=2e-2
        )

    def test_grouped_direct_minimum_ctas(self):
        self._run_case([128], block_size=256, seed=20260822)

    def test_invalid_active_block_is_rejected(self):
        inputs = list(
            make_cuda_case([17], block_size=16, seed=20260820)
        )
        inputs[3][0, 1] = -1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            paged_decode_attention_cutlass(*inputs)

    def test_cpu_query_is_rejected(self):
        query = torch.zeros((1, 32, 128), dtype=torch.float16)
        cache = torch.zeros((1, 16, 4, 128), dtype=torch.float16)
        block_tables = torch.zeros((1, 1), dtype=torch.int32)
        context_lens = torch.ones(1, dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            paged_decode_attention_cutlass(
                query,
                cache,
                cache,
                block_tables,
                context_lens,
            )


if __name__ == "__main__":
    unittest.main()
