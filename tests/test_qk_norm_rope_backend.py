import unittest
from unittest.mock import patch

import torch
from torch import nn

from bench import build_parser, config_from_args, make_config_echo
from kernels.attention import qk_norm_rope_reference
from nanovllm.config import Config
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import RotaryEmbedding
from nanovllm.models.qwen3 import (
    Qwen3Attention,
    configure_qk_norm_rope_backend,
    resolve_qk_norm_rope_backend,
)


def make_attention_shell(
    *,
    num_heads=32,
    num_kv_heads=4,
    head_dim=128,
    qkv_bias=False,
):
    attention = Qwen3Attention.__new__(Qwen3Attention)
    nn.Module.__init__(attention)
    attention.num_heads = num_heads
    attention.num_kv_heads = num_kv_heads
    attention.head_dim = head_dim
    attention.qkv_bias = qkv_bias
    attention.qk_norm_rope_backend = "torch"
    attention.rotary_emb = RotaryEmbedding(
        head_dim,
        head_dim,
        32,
        1_000_000.0,
    )
    if not qkv_bias:
        attention.q_norm = RMSNorm(head_dim)
        attention.k_norm = RMSNorm(head_dim)
    return attention


class QKNormRoPEBackendResolutionTest(unittest.TestCase):
    def test_supported_cutlass_contract_is_selected(self):
        actual = resolve_qk_norm_rope_backend(
            "cutlass",
            torch.float16,
            num_heads=32,
            num_kv_heads=4,
            head_dim=128,
            qkv_bias=False,
        )
        self.assertEqual(actual, ("cutlass", None))

    def test_unsupported_contract_falls_back_with_reasons(self):
        backend, reason = resolve_qk_norm_rope_backend(
            "cutlass",
            torch.bfloat16,
            num_heads=16,
            num_kv_heads=2,
            head_dim=64,
            qkv_bias=True,
        )
        self.assertEqual(backend, "torch")
        self.assertIn("dtype=torch.bfloat16", reason)
        self.assertIn("local_num_heads=16", reason)
        self.assertIn("local_num_kv_heads=2", reason)
        self.assertIn("head_dim=64", reason)
        self.assertIn("qkv_bias=True", reason)

    def test_torch_does_not_apply_cutlass_constraints(self):
        actual = resolve_qk_norm_rope_backend(
            "torch",
            torch.bfloat16,
            num_heads=16,
            num_kv_heads=2,
            head_dim=64,
            qkv_bias=True,
        )
        self.assertEqual(actual, ("torch", None))

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be one of"):
            resolve_qk_norm_rope_backend(
                "unknown",
                torch.float16,
                32,
                4,
                128,
                False,
            )

    @patch("nanovllm.config.os.path.isdir", return_value=True)
    def test_config_rejects_unknown_backend(self, _isdir):
        with self.assertRaisesRegex(
            ValueError,
            'must be "torch" or "cutlass"',
        ):
            Config("/model", qk_norm_rope_backend="unknown")

    @patch("nanovllm.config.AutoConfig.from_pretrained")
    @patch("nanovllm.config.os.path.isdir", return_value=True)
    def test_cutlass_does_not_require_eager_mode(
        self,
        _isdir,
        from_pretrained,
    ):
        from_pretrained.return_value.max_position_embeddings = 4096
        config = Config(
            "/model",
            qk_norm_rope_backend="cutlass",
            enforce_eager=False,
        )
        self.assertEqual(config.qk_norm_rope_backend, "cutlass")

    def test_configure_sets_every_qwen3_attention_module(self):
        model = nn.ModuleList(
            [make_attention_shell(), make_attention_shell()]
        )
        actual = configure_qk_norm_rope_backend(
            model,
            "cutlass",
            torch.float16,
        )
        self.assertEqual(actual, ("cutlass", None))
        self.assertTrue(
            all(
                module.qk_norm_rope_backend == "cutlass"
                for module in model
            )
        )

    def test_configure_falls_back_for_entire_model(self):
        supported = make_attention_shell()
        unsupported = make_attention_shell(num_kv_heads=2)
        model = nn.ModuleList([supported, unsupported])

        backend, reason = configure_qk_norm_rope_backend(
            model,
            "cutlass",
            torch.float16,
        )

        self.assertEqual(backend, "torch")
        self.assertIn("local_num_kv_heads=2", reason)
        self.assertEqual(supported.qk_norm_rope_backend, "torch")
        self.assertEqual(unsupported.qk_norm_rope_backend, "torch")

    def test_non_qwen3_model_falls_back(self):
        backend, reason = configure_qk_norm_rope_backend(
            nn.Linear(4, 4),
            "cutlass",
            torch.float16,
        )
        self.assertEqual(backend, "torch")
        self.assertIn("no Qwen3 attention", reason)

    def test_benchmark_cli_records_requested_backend(self):
        args = build_parser().parse_args(
            ["--qk-norm-rope-backend", "cutlass"]
        )
        config = config_from_args(args)
        self.assertEqual(config.qk_norm_rope_backend, "cutlass")
        self.assertEqual(
            make_config_echo(config)["qk_norm_rope_backend_requested"],
            "cutlass",
        )


class QKNormRoPEBackendRoutingTest(unittest.TestCase):
    def test_cutlass_route_uses_norm_weights_and_rope_cache(self):
        attention = make_attention_shell()
        attention.qk_norm_rope_backend = "cutlass"
        query = torch.zeros((2, 32, 128), dtype=torch.float16)
        key = torch.zeros((2, 4, 128), dtype=torch.float16)
        positions = torch.tensor([0, 1], dtype=torch.int64)
        expected = (torch.ones_like(query), torch.ones_like(key))

        with patch(
            "nanovllm.models.qwen3._cutlass_qk_norm_rope",
            return_value=expected,
        ) as cutlass:
            actual = attention.apply_qk_norm_rope(
                positions,
                query,
                key,
            )

        self.assertIs(actual, expected)
        cutlass.assert_called_once_with(
            query,
            key,
            attention.q_norm.weight,
            attention.k_norm.weight,
            positions,
            attention.rotary_emb.cos_sin_cache,
            attention.q_norm.eps,
        )

    def test_invalid_module_backend_fails_clearly(self):
        attention = make_attention_shell()
        attention.qk_norm_rope_backend = "unknown"
        with self.assertRaisesRegex(
            RuntimeError,
            r"unknown Q/K RMSNorm \+ RoPE backend",
        ):
            attention.apply_qk_norm_rope(
                torch.zeros(1, dtype=torch.int64),
                torch.zeros((1, 32, 128)),
                torch.zeros((1, 4, 128)),
            )


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA and the compiled CuTe kernel are required",
)
class QKNormRoPEBackendCudaIntegrationTest(unittest.TestCase):
    def _make_cuda_case(self, num_tokens, seed):
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)
        attention = make_attention_shell()
        attention.q_norm.cuda().half()
        attention.k_norm.cuda().half()
        attention.rotary_emb.cuda()
        attention.q_norm.weight.data.normal_(generator=generator)
        attention.k_norm.weight.data.normal_(generator=generator)
        attention.qk_norm_rope_backend = "cutlass"
        qkv = torch.randn(
            (num_tokens, 5120),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        query_flat, key_flat, _ = qkv.split((4096, 512, 512), dim=-1)
        query = query_flat.view(num_tokens, 32, 128)
        key = key_flat.view(num_tokens, 4, 128)
        positions = torch.randint(
            32,
            (num_tokens,),
            dtype=torch.int64,
            device="cuda",
            generator=generator,
        )
        return attention, qkv, query, key, positions, generator

    def test_model_route_matches_reference(self):
        attention, _, query, key, positions, _ = self._make_cuda_case(
            17,
            20260908,
        )
        expected_query, expected_key = qk_norm_rope_reference(
            query,
            key,
            attention.q_norm.weight,
            attention.k_norm.weight,
            positions,
            attention.rotary_emb.cos_sin_cache,
            attention.q_norm.eps,
        )

        actual_query, actual_key = attention.apply_qk_norm_rope(
            positions,
            query,
            key,
        )
        torch.cuda.synchronize()

        torch.testing.assert_close(
            actual_query,
            expected_query,
            atol=5e-3,
            rtol=5e-3,
        )
        torch.testing.assert_close(
            actual_key,
            expected_key,
            atol=5e-3,
            rtol=5e-3,
        )

    def test_model_route_is_cuda_graph_capturable(self):
        (
            attention,
            static_qkv,
            static_query,
            static_key,
            static_positions,
            generator,
        ) = self._make_cuda_case(4, 20260909)
        attention.apply_qk_norm_rope(
            static_positions,
            static_query,
            static_key,
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_query, captured_key = attention.apply_qk_norm_rope(
                static_positions,
                static_query,
                static_key,
            )

        replay_qkv = torch.randn(
            static_qkv.shape,
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        replay_positions = torch.randint(
            32,
            static_positions.shape,
            dtype=torch.int64,
            device="cuda",
            generator=generator,
        )
        static_qkv.copy_(replay_qkv)
        static_positions.copy_(replay_positions)
        graph.replay()
        torch.cuda.synchronize()

        expected_query, expected_key = qk_norm_rope_reference(
            static_query,
            static_key,
            attention.q_norm.weight,
            attention.k_norm.weight,
            static_positions,
            attention.rotary_emb.cos_sin_cache,
            attention.q_norm.eps,
        )
        torch.testing.assert_close(
            captured_query,
            expected_query,
            atol=5e-3,
            rtol=5e-3,
        )
        torch.testing.assert_close(
            captured_key,
            expected_key,
            atol=5e-3,
            rtol=5e-3,
        )


if __name__ == "__main__":
    unittest.main()
