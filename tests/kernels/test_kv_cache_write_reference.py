import unittest

import torch

from kernels.attention.kv_cache_write_reference import (
    kv_cache_write_reference,
)


class KVCacheWriteReferenceTest(unittest.TestCase):
    def test_random_noncontiguous_slots_and_skip_match_manual_writes(self):
        generator = torch.Generator().manual_seed(20260910)
        tokens = 5
        qkv = torch.randn(
            (tokens, 5120),
            dtype=torch.float16,
            generator=generator,
        )
        _, key_flat, value_flat = qkv.split((4096, 512, 512), dim=-1)
        key = key_flat.view(tokens, 4, 128).contiguous()
        value = value_flat.view(tokens, 4, 128)
        self.assertFalse(value.is_contiguous())
        key_cache = torch.randn(
            (3, 4, 4, 128),
            dtype=torch.float16,
            generator=generator,
        )
        value_cache = torch.randn(
            key_cache.shape,
            dtype=torch.float16,
            generator=generator,
        )
        expected_key = key_cache.clone()
        expected_value = value_cache.clone()
        slots = torch.tensor([7, -1, 2, 11, 5], dtype=torch.int32)
        for token, slot in enumerate(slots.tolist()):
            if slot >= 0:
                expected_key.view(-1, 4, 128)[slot] = key[token]
                expected_value.view(-1, 4, 128)[slot] = value[token]

        actual_key, actual_value = kv_cache_write_reference(
            key,
            value,
            key_cache,
            value_cache,
            slots,
        )

        self.assertIs(actual_key, key_cache)
        self.assertIs(actual_value, value_cache)
        torch.testing.assert_close(actual_key, expected_key, atol=0, rtol=0)
        torch.testing.assert_close(
            actual_value,
            expected_value,
            atol=0,
            rtol=0,
        )

    def test_bfloat16_dtype_is_preserved(self):
        key = torch.ones((2, 1, 4), dtype=torch.bfloat16)
        value = torch.full_like(key, 2.0)
        key_cache = torch.zeros((1, 4, 1, 4), dtype=torch.bfloat16)
        value_cache = torch.zeros_like(key_cache)
        slots = torch.tensor([3, 1], dtype=torch.int64)

        kv_cache_write_reference(
            key,
            value,
            key_cache,
            value_cache,
            slots,
        )

        self.assertEqual(key_cache.dtype, torch.bfloat16)
        torch.testing.assert_close(
            key_cache.view(4, 1, 4)[slots],
            key,
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            value_cache.view(4, 1, 4)[slots],
            value,
            atol=0,
            rtol=0,
        )

    def test_invalid_inputs_fail_clearly(self):
        key = torch.zeros((2, 1, 4), dtype=torch.float16)
        value = torch.zeros_like(key)
        key_cache = torch.zeros((1, 4, 1, 4), dtype=torch.float16)
        value_cache = torch.zeros_like(key_cache)
        slots = torch.tensor([0, 1], dtype=torch.int32)
        cases = (
            (lambda: kv_cache_write_reference(key[0], value, key_cache, value_cache, slots), ValueError, "3-D"),
            (lambda: kv_cache_write_reference(key, value[:1], key_cache, value_cache, slots), ValueError, "same shape"),
            (lambda: kv_cache_write_reference(key, value.float(), key_cache, value_cache, slots), TypeError, "same dtype"),
            (lambda: kv_cache_write_reference(key, value, key_cache[:, :, :, :3], value_cache[:, :, :, :3], slots), ValueError, "match key/value"),
            (lambda: kv_cache_write_reference(key, value, key_cache, value_cache, slots[:1]), ValueError, "one entry per token"),
            (lambda: kv_cache_write_reference(key, value, key_cache, value_cache, slots.float()), TypeError, "int32 or int64"),
            (lambda: kv_cache_write_reference(key, value, key_cache, value_cache, torch.tensor([0, -2], dtype=torch.int32)), ValueError, "-1 or non-negative"),
            (lambda: kv_cache_write_reference(key, value, key_cache, value_cache, torch.tensor([0, 4], dtype=torch.int32)), ValueError, "capacity"),
            (lambda: kv_cache_write_reference(key, value, key_cache, value_cache, torch.tensor([1, 1], dtype=torch.int32)), ValueError, "unique"),
        )
        for action, error_type, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(error_type, message):
                    action()


if __name__ == "__main__":
    unittest.main()
