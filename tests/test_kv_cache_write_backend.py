import unittest
from unittest.mock import patch

import torch
from torch import nn

from bench import build_parser, config_from_args, make_config_echo
from kernels.attention.kv_cache_write_reference import (
    kv_cache_write_reference,
)
from nanovllm.config import Config
from nanovllm.layers.attention import (
    Attention,
    configure_kv_cache_write_backend,
    preload_cutlass_kv_cache_write,
    resolve_kv_cache_write_backend,
    store_kvcache,
)
from nanovllm.utils.context import (
    AttentionMetadata,
    reset_context,
    set_context,
)


class KVCacheWriteBackendResolutionTest(unittest.TestCase):
    def test_supported_cutlass_contract_is_selected(self):
        actual = resolve_kv_cache_write_backend(
            "cutlass",
            torch.float16,
            num_kv_heads=4,
            head_dim=128,
        )
        self.assertEqual(actual, ("cutlass", None))

    def test_unsupported_contract_falls_back_with_reasons(self):
        backend, reason = resolve_kv_cache_write_backend(
            "cutlass",
            torch.bfloat16,
            num_kv_heads=2,
            head_dim=64,
        )
        self.assertEqual(backend, "triton")
        self.assertIn("dtype=torch.bfloat16", reason)
        self.assertIn("local_num_kv_heads=2", reason)
        self.assertIn("head_dim=64", reason)

    def test_triton_does_not_apply_cutlass_constraints(self):
        actual = resolve_kv_cache_write_backend(
            "triton",
            torch.bfloat16,
            num_kv_heads=2,
            head_dim=64,
        )
        self.assertEqual(actual, ("triton", None))

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be one of"):
            resolve_kv_cache_write_backend(
                "unknown",
                torch.float16,
                num_kv_heads=4,
                head_dim=128,
            )

    @patch("nanovllm.config.os.path.isdir", return_value=True)
    def test_config_rejects_unknown_backend(self, _isdir):
        with self.assertRaisesRegex(
            ValueError,
            'must be "triton" or "cutlass"',
        ):
            Config("/model", kv_cache_write_backend="unknown")

    @patch("nanovllm.config.AutoConfig.from_pretrained")
    @patch("nanovllm.config.os.path.isdir", return_value=True)
    def test_cutlass_allows_cuda_graph_mode(self, _isdir, from_pretrained):
        from_pretrained.return_value.max_position_embeddings = 4096
        config = Config(
            "/model",
            kv_cache_write_backend="cutlass",
            enforce_eager=False,
        )
        self.assertEqual(config.kv_cache_write_backend, "cutlass")

    def test_configure_sets_every_attention_module(self):
        model = nn.ModuleList(
            [
                Attention(32, 128, 0.125, 4),
                Attention(32, 128, 0.125, 4),
            ]
        )
        actual = configure_kv_cache_write_backend(
            model,
            "cutlass",
            torch.float16,
        )
        self.assertEqual(actual, ("cutlass", None))
        self.assertTrue(
            all(
                module.kv_cache_write_backend == "cutlass"
                for module in model
            )
        )

    def test_configure_falls_back_for_entire_model(self):
        supported = Attention(32, 128, 0.125, 4)
        unsupported = Attention(32, 128, 0.125, 2)
        model = nn.ModuleList([supported, unsupported])

        backend, reason = configure_kv_cache_write_backend(
            model,
            "cutlass",
            torch.float16,
        )

        self.assertEqual(backend, "triton")
        self.assertIn("local_num_kv_heads=2", reason)
        self.assertEqual(supported.kv_cache_write_backend, "triton")
        self.assertEqual(unsupported.kv_cache_write_backend, "triton")

    def test_benchmark_cli_records_requested_backend(self):
        args = build_parser().parse_args(
            ["--kv-cache-write-backend", "cutlass"]
        )
        config = config_from_args(args)
        self.assertEqual(config.kv_cache_write_backend, "cutlass")
        self.assertEqual(
            make_config_echo(config)[
                "kv_cache_write_backend_requested"
            ],
            "cutlass",
        )


class KVCacheWriteBackendRoutingTest(unittest.TestCase):
    @patch("nanovllm.layers.attention._cutlass_store_kvcache")
    def test_cutlass_route(self, cutlass_store):
        tensors = [torch.zeros((1, 4, 128)) for _ in range(2)]
        caches = [torch.zeros((1, 1, 4, 128)) for _ in range(2)]
        slots = torch.zeros(1, dtype=torch.int32)
        expected = tuple(caches)
        cutlass_store.return_value = expected

        actual = store_kvcache(
            *tensors,
            *caches,
            slots,
            backend="cutlass",
        )

        self.assertIs(actual, expected)
        cutlass_store.assert_called_once_with(
            *tensors,
            *caches,
            slots,
        )

    @patch("nanovllm.layers.attention._triton_store_kvcache")
    def test_default_route_remains_triton(self, triton_store):
        tensors = [torch.zeros((1, 4, 128)) for _ in range(2)]
        caches = [torch.zeros((1, 1, 4, 128)) for _ in range(2)]
        slots = torch.zeros(1, dtype=torch.int32)
        store_kvcache(*tensors, *caches, slots)
        triton_store.assert_called_once_with(*tensors, *caches, slots)

    def test_invalid_runtime_backend_fails_clearly(self):
        tensor = torch.zeros((1, 4, 128))
        cache = torch.zeros((1, 1, 4, 128))
        slots = torch.zeros(1, dtype=torch.int32)
        with self.assertRaisesRegex(
            RuntimeError,
            "unknown KV cache write backend",
        ):
            store_kvcache(
                tensor,
                tensor,
                cache,
                cache,
                slots,
                backend="unknown",
            )

    @patch("nanovllm.layers.attention.store_kvcache")
    @patch("nanovllm.layers.attention.flash_attn_varlen_func")
    def test_attention_forwards_selected_backend(
        self,
        flash_attention,
        cache_write,
    ):
        attention = Attention(32, 128, 0.125, 4)
        attention.kv_cache_write_backend = "cutlass"
        attention.k_cache = torch.zeros((1, 1, 4, 128))
        attention.v_cache = torch.zeros_like(attention.k_cache)
        query = torch.zeros((1, 32, 128))
        key = torch.zeros((1, 4, 128))
        value = torch.zeros_like(key)
        slots = torch.zeros(1, dtype=torch.int32)
        flash_attention.return_value = torch.ones_like(query)
        set_context(
            AttentionMetadata(
                slot_mapping=slots,
                num_extend_tokens=1,
                extend_cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
                extend_cu_seqlens_k=torch.tensor([0, 1], dtype=torch.int32),
                max_extend_seqlen_q=1,
                max_extend_seqlen_k=1,
            )
        )
        try:
            attention(query, key, value)
        finally:
            reset_context()

        cache_write.assert_called_once_with(
            key,
            value,
            attention.k_cache,
            attention.v_cache,
            slots,
            "cutlass",
        )


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA and the compiled CuTe kernel are required",
)
class KVCacheWriteBackendCudaIntegrationTest(unittest.TestCase):
    def _make_case(self, num_tokens, seed):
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
        key_cache = torch.zeros(
            (2, 16, 4, 128),
            dtype=torch.float16,
            device="cuda",
        )
        value_cache = torch.zeros_like(key_cache)
        slots = torch.randperm(
            32,
            dtype=torch.int64,
            device="cuda",
            generator=generator,
        )[:num_tokens].to(torch.int32)
        return key, value, key_cache, value_cache, slots

    def test_attention_backend_route_matches_reference(self):
        key, value, key_cache, value_cache, slots = self._make_case(
            17,
            20260914,
        )
        expected_key = key_cache.clone()
        expected_value = value_cache.clone()
        kv_cache_write_reference(
            key,
            value,
            expected_key,
            expected_value,
            slots,
        )

        store_kvcache(
            key,
            value,
            key_cache,
            value_cache,
            slots,
            backend="cutlass",
        )
        torch.cuda.synchronize()

        torch.testing.assert_close(key_cache, expected_key, atol=0, rtol=0)
        torch.testing.assert_close(
            value_cache,
            expected_value,
            atol=0,
            rtol=0,
        )

    def test_cutlass_route_can_be_captured_and_replayed(self):
        key, value, key_cache, value_cache, slots = self._make_case(
            8,
            20260915,
        )
        preload_cutlass_kv_cache_write()
        store_kvcache(
            key,
            value,
            key_cache,
            value_cache,
            slots,
            backend="cutlass",
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            store_kvcache(
                key,
                value,
                key_cache,
                value_cache,
                slots,
                backend="cutlass",
            )

        key_cache.zero_()
        value_cache.zero_()
        key.add_(1)
        value.add_(2)
        expected_key = key_cache.clone()
        expected_value = value_cache.clone()
        kv_cache_write_reference(
            key,
            value,
            expected_key,
            expected_value,
            slots,
        )
        graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(key_cache, expected_key, atol=0, rtol=0)
        torch.testing.assert_close(
            value_cache,
            expected_value,
            atol=0,
            rtol=0,
        )


if __name__ == "__main__":
    unittest.main()
