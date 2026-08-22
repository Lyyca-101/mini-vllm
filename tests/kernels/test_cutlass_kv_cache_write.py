import unittest

import torch

from kernels.attention import (
    cutlass_kv_cache_write,
    kv_cache_write_reference,
)


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA and the compiled CuTe kernel are required",
)
class CutlassKVCacheWriteTest(unittest.TestCase):
    def _run_case(self, num_tokens, slots, seed):
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)
        qkv = torch.randn(
            (num_tokens, 5120),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        _, key_flat, value_flat = qkv.split((4096, 512, 512), dim=-1)
        key = key_flat.view(num_tokens, 4, 128).contiguous()
        value = value_flat.view(num_tokens, 4, 128)
        self.assertEqual(key.stride(0), 512)
        if num_tokens > 1:
            self.assertEqual(value.stride(0), 5120)

        key_cache = torch.randn(
            (2, 16, 4, 128),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        value_cache = torch.randn(
            key_cache.shape,
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        expected_key_cache = key_cache.clone()
        expected_value_cache = value_cache.clone()
        slot_mapping = torch.tensor(slots, dtype=torch.int32, device="cuda")
        kv_cache_write_reference(
            key,
            value,
            expected_key_cache,
            expected_value_cache,
            slot_mapping,
        )

        actual_key_cache, actual_value_cache = cutlass_kv_cache_write(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
        )
        torch.cuda.synchronize()

        self.assertEqual(actual_key_cache.data_ptr(), key_cache.data_ptr())
        self.assertEqual(actual_value_cache.data_ptr(), value_cache.data_ptr())
        torch.testing.assert_close(
            actual_key_cache,
            expected_key_cache,
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            actual_value_cache,
            expected_value_cache,
            atol=0,
            rtol=0,
        )

    def test_decode_single_token(self):
        self._run_case(1, [31], 20260911)

    def test_random_noncontiguous_slots_and_skip(self):
        self._run_case(7, [17, -1, 2, 31, 5, 12, 8], 20260912)

    def test_prefill_tokens(self):
        slots = torch.randperm(32, generator=torch.Generator().manual_seed(7))
        self._run_case(32, slots.tolist(), 20260913)

    def test_cpu_input_is_rejected(self):
        key = torch.zeros((1, 4, 128), dtype=torch.float16)
        cache = torch.zeros((1, 16, 4, 128), dtype=torch.float16)
        slots = torch.zeros(1, dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            cutlass_kv_cache_write(key, key, cache, cache.clone(), slots)

    def test_contract_errors_are_clear(self):
        key = torch.zeros((2, 4, 128), dtype=torch.float16, device="cuda")
        value = torch.zeros_like(key)
        key_cache = torch.zeros(
            (1, 16, 4, 128), dtype=torch.float16, device="cuda"
        )
        value_cache = torch.zeros_like(key_cache)
        slots = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        with self.assertRaisesRegex(TypeError, "float16"):
            cutlass_kv_cache_write(
                key.float(), value, key_cache, value_cache, slots
            )
        with self.assertRaisesRegex(TypeError, "int32"):
            cutlass_kv_cache_write(
                key, value, key_cache, value_cache, slots.long()
            )
        with self.assertRaisesRegex(ValueError, "capacity"):
            cutlass_kv_cache_write(
                key,
                value,
                key_cache,
                value_cache,
                torch.tensor([0, 16], dtype=torch.int32, device="cuda"),
            )
        with self.assertRaisesRegex(ValueError, "unique"):
            cutlass_kv_cache_write(
                key,
                value,
                key_cache,
                value_cache,
                torch.tensor([1, 1], dtype=torch.int32, device="cuda"),
            )


if __name__ == "__main__":
    unittest.main()
