import unittest

import torch

from kernels.attention import qk_norm_rope_reference


class QKNormRoPEReferenceTest(unittest.TestCase):
    def test_matches_independent_oracle_on_real_qkv_split_views(self):
        generator = torch.Generator().manual_seed(20260904)
        num_tokens = 3
        head_dim = 128
        qkv = torch.randn(
            (num_tokens, (32 + 2 * 4) * head_dim),
            generator=generator,
            dtype=torch.float16,
        )
        query_flat, key_flat, _ = qkv.split((4096, 512, 512), dim=-1)
        query = query_flat.view(num_tokens, 32, head_dim)
        key = key_flat.view(num_tokens, 4, head_dim)
        self.assertFalse(query.is_contiguous())
        self.assertFalse(key.is_contiguous())

        query_weight = torch.randn(
            head_dim,
            generator=generator,
            dtype=torch.float16,
        )
        key_weight = torch.randn(
            head_dim,
            generator=generator,
            dtype=torch.float16,
        )
        positions = torch.tensor([7, 2, 11], dtype=torch.int64)
        frequencies = torch.randn(
            (16, 1, head_dim // 2),
            generator=generator,
            dtype=torch.float32,
        )
        cache = torch.cat((frequencies.cos(), frequencies.sin()), dim=-1)

        actual_query, actual_key = qk_norm_rope_reference(
            query,
            key,
            query_weight,
            key_weight,
            positions,
            cache,
        )

        cos, sin = cache[positions].chunk(2, dim=-1)

        def oracle(x, weight):
            x_fp32 = x.float()
            normalized = (
                x_fp32
                * torch.rsqrt(
                    (x_fp32 * x_fp32).sum(dim=-1, keepdim=True)
                    / head_dim
                    + 1e-6
                )
            ).to(x.dtype) * weight
            first = normalized[..., : head_dim // 2].float()
            second = normalized[..., head_dim // 2 :].float()
            return torch.cat(
                (
                    first * cos - second * sin,
                    second * cos + first * sin,
                ),
                dim=-1,
            ).to(x.dtype)

        torch.testing.assert_close(
            actual_query,
            oracle(query, query_weight),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            actual_key,
            oracle(key, key_weight),
            atol=0,
            rtol=0,
        )

    def test_bfloat16_shape_and_dtype_are_preserved(self):
        query = torch.ones((2, 2, 4), dtype=torch.bfloat16)
        key = torch.ones((2, 1, 4), dtype=torch.bfloat16)
        weight = torch.ones(4, dtype=torch.bfloat16)
        positions = torch.tensor([0, 1], dtype=torch.int32)
        cache = torch.tensor(
            [[[1.0, 1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0, 1.0]]],
            dtype=torch.float32,
        )

        query_output, key_output = qk_norm_rope_reference(
            query,
            key,
            weight,
            weight,
            positions,
            cache,
        )

        self.assertEqual(query_output.shape, query.shape)
        self.assertEqual(key_output.shape, key.shape)
        self.assertEqual(query_output.dtype, torch.bfloat16)
        self.assertEqual(key_output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(query_output).all().item())
        self.assertTrue(torch.isfinite(key_output).all().item())

    def test_zero_input_is_finite(self):
        query = torch.zeros((1, 2, 4), dtype=torch.float16)
        key = torch.zeros((1, 1, 4), dtype=torch.float16)
        weight = torch.ones(4, dtype=torch.float16)
        positions = torch.zeros(1, dtype=torch.int64)
        cache = torch.ones((1, 1, 4), dtype=torch.float32)

        query_output, key_output = qk_norm_rope_reference(
            query,
            key,
            weight,
            weight,
            positions,
            cache,
        )

        self.assertTrue(torch.equal(query_output, torch.zeros_like(query)))
        self.assertTrue(torch.equal(key_output, torch.zeros_like(key)))

    def test_invalid_inputs_fail_clearly(self):
        query = torch.zeros((2, 2, 4), dtype=torch.float16)
        key = torch.zeros((2, 1, 4), dtype=torch.float16)
        weight = torch.ones(4, dtype=torch.float16)
        positions = torch.tensor([0, 1], dtype=torch.int64)
        cache = torch.ones((2, 1, 4), dtype=torch.float32)

        cases = (
            (lambda: qk_norm_rope_reference(query[0], key, weight, weight, positions, cache), ValueError, "3-D"),
            (lambda: qk_norm_rope_reference(query, key[:1], weight, weight, positions, cache), ValueError, "token count"),
            (lambda: qk_norm_rope_reference(query[..., :3], key[..., :3], weight[:3], weight[:3], positions, cache[..., :3]), ValueError, "even"),
            (lambda: qk_norm_rope_reference(query, key, weight[:3], weight, positions, cache), ValueError, "query_weight"),
            (lambda: qk_norm_rope_reference(query, key, weight.float(), weight, positions, cache), TypeError, "share dtype"),
            (lambda: qk_norm_rope_reference(query, key, weight, weight, positions.float(), cache), TypeError, "int32 or int64"),
            (lambda: qk_norm_rope_reference(query, key, weight, weight, torch.tensor([0, 2]), cache), ValueError, "capacity"),
            (lambda: qk_norm_rope_reference(query, key, weight, weight, positions, cache.half()), TypeError, "float32"),
            (lambda: qk_norm_rope_reference(query, key, weight, weight, positions, cache, eps=0.0), ValueError, "finite and positive"),
        )
        for action, error_type, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(error_type, message):
                    action()


if __name__ == "__main__":
    unittest.main()
