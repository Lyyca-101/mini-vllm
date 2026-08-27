import unittest
from unittest.mock import patch

import torch

from bench import build_parser, config_from_args, make_phase_stats
from nanovllm.config import Config
from nanovllm.layers.attention import (
    Attention,
    resolve_decode_attention_backend,
)
from nanovllm.utils.context import (
    AttentionMetadata,
    reset_context,
    set_context,
)


class DecodeAttentionBackendResolutionTest(unittest.TestCase):
    def test_supported_cutlass_contract_is_selected(self):
        actual = resolve_decode_attention_backend(
            "cutlass",
            torch.float16,
            num_heads=32,
            num_kv_heads=4,
            head_dim=128,
            block_size=256,
        )
        self.assertEqual(actual, ("cutlass", None))

    def test_unsupported_contract_falls_back_with_reasons(self):
        backend, reason = resolve_decode_attention_backend(
            "cutlass",
            torch.bfloat16,
            num_heads=31,
            num_kv_heads=4,
            head_dim=64,
            block_size=512,
        )
        self.assertEqual(backend, "flash")
        self.assertIn("dtype=torch.bfloat16", reason)
        self.assertIn("head_dim=64", reason)
        self.assertIn("invalid GQA heads", reason)
        self.assertIn("block_size=512", reason)

    def test_flash_does_not_apply_cutlass_constraints(self):
        actual = resolve_decode_attention_backend(
            "flash",
            torch.bfloat16,
            num_heads=31,
            num_kv_heads=4,
            head_dim=64,
            block_size=512,
        )
        self.assertEqual(actual, ("flash", None))

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be one of"):
            resolve_decode_attention_backend(
                "unknown",
                torch.float16,
                num_heads=32,
                num_kv_heads=4,
                head_dim=128,
                block_size=256,
            )

    @patch("nanovllm.config.os.path.isdir", return_value=True)
    def test_config_rejects_unknown_backend(self, _isdir):
        with self.assertRaisesRegex(
            ValueError, "must be \"flash\" or \"cutlass\""
        ):
            Config("/model", decode_attention_backend="unknown")

    @patch("nanovllm.config.os.path.isdir", return_value=True)
    def test_cutlass_requires_eager_mode(self, _isdir):
        with self.assertRaisesRegex(ValueError, "enforce_eager=True"):
            Config(
                "/model",
                decode_attention_backend="cutlass",
                enforce_eager=False,
            )

    def test_benchmark_phase_stats_include_single_latency(self):
        steps = [
            {
                "execution_shape": "extend",
                "step_time_s": 0.1,
                "extend_token_count": 8,
                "single_token_count": 0,
                "total_scheduled_tokens": 8,
            },
            {
                "execution_shape": "single",
                "step_time_s": 0.2,
                "extend_token_count": 0,
                "single_token_count": 4,
                "total_scheduled_tokens": 4,
            },
            {
                "execution_shape": "single",
                "step_time_s": 0.4,
                "extend_token_count": 0,
                "single_token_count": 2,
                "total_scheduled_tokens": 2,
            },
        ]
        stats = make_phase_stats(steps)
        self.assertEqual(stats["scheduled_tokens"], 14)
        self.assertEqual(stats["extend_tokens"], 8)
        self.assertEqual(stats["single_tokens"], 6)
        self.assertAlmostEqual(stats["single_step_time_avg_s"], 0.3)
        self.assertAlmostEqual(stats["single_step_time_p50_s"], 0.2)
        self.assertAlmostEqual(stats["single_step_time_p90_s"], 0.4)

    def test_benchmark_cli_records_backend(self):
        args = build_parser().parse_args(
            [
                "--decode-attention-backend",
                "cutlass",
                "--enforce-eager",
            ]
        )
        config = config_from_args(args)
        self.assertEqual(config.decode_attention_backend, "cutlass")
        self.assertTrue(config.enforce_eager)


class AttentionDecodeRoutingTest(unittest.TestCase):
    def setUp(self):
        self.attention = Attention(32, 128, 0.125, 4)
        self.query = torch.zeros((2, 32, 128), dtype=torch.float16)
        self.cache = torch.zeros(
            (3, 256, 4, 128), dtype=torch.float16
        )
        self.block_tables = torch.zeros((2, 1), dtype=torch.int32)
        self.context_lens = torch.tensor([128, 256], dtype=torch.int32)
        self.context = type(
            "DecodeContext",
            (),
            {
                "single_block_tables": self.block_tables,
                "single_context_lens": self.context_lens,
            },
        )()

    def tearDown(self):
        reset_context()

    @patch("nanovllm.layers.attention._cutlass_decode_attention")
    def test_cutlass_decode_route(self, cutlass_decode):
        expected = torch.ones_like(self.query)
        cutlass_decode.return_value = expected
        self.attention.decode_attention_backend = "cutlass"

        actual = self.attention.decode(
            self.query, self.cache, self.cache, self.context
        )

        self.assertIs(actual, expected)
        cutlass_decode.assert_called_once_with(
            self.query,
            self.cache,
            self.cache,
            self.block_tables,
            self.context_lens,
            self.attention.scale,
        )

    @patch("nanovllm.layers.attention.flash_attn_with_kvcache")
    def test_flash_decode_route(self, flash_decode):
        expected = torch.ones_like(self.query)
        flash_decode.return_value = expected.unsqueeze(1)

        actual = self.attention.decode(
            self.query, self.cache, self.cache, self.context
        )

        torch.testing.assert_close(actual, expected)
        _, kwargs = flash_decode.call_args
        self.assertTrue(kwargs["causal"])
        self.assertIs(kwargs["block_table"], self.block_tables)
        self.assertIs(kwargs["cache_seqlens"], self.context_lens)

    @patch("nanovllm.layers.attention.store_kvcache")
    @patch("nanovllm.layers.attention.flash_attn_varlen_func")
    def test_heterogeneous_batch_routes_only_single_slice(
        self,
        flash_prefill,
        _store_kvcache,
    ):
        query = torch.zeros((3, 32, 128), dtype=torch.float16)
        key = torch.zeros((3, 4, 128), dtype=torch.float16)
        value = torch.zeros_like(key)
        self.attention.k_cache = self.cache
        self.attention.v_cache = self.cache
        flash_prefill.return_value = torch.ones((2, 32, 128))

        set_context(
            AttentionMetadata(
                slot_mapping=torch.tensor([0, 1, 2], dtype=torch.int32),
                num_extend_tokens=2,
                extend_cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
                extend_cu_seqlens_k=torch.tensor([0, 2], dtype=torch.int32),
                max_extend_seqlen_q=2,
                max_extend_seqlen_k=2,
                single_context_lens=torch.tensor([128], dtype=torch.int32),
                single_block_tables=torch.zeros((1, 1), dtype=torch.int32),
            )
        )
        decode_output = torch.full((1, 32, 128), 2.0)
        with patch.object(
            self.attention,
            "decode",
            return_value=decode_output,
        ) as decode:
            actual = self.attention(query, key, value)

        self.assertEqual(tuple(actual.shape), (3, 32, 128))
        torch.testing.assert_close(actual[:2], torch.ones_like(actual[:2]))
        torch.testing.assert_close(actual[2:], decode_output)
        decode.assert_called_once()


if __name__ == "__main__":
    unittest.main()
