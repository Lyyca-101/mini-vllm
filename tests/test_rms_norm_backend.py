import unittest
from unittest.mock import patch

import torch
from torch import nn

from bench import (
    build_parser,
    config_from_args,
    make_config_echo,
)
from kernels.norm import add_rms_norm_reference, rms_norm_reference
from nanovllm.config import Config
from nanovllm.layers.layernorm import (
    RMSNorm,
    configure_rms_norm_backend,
    resolve_rms_norm_backend,
)


class RMSNormBackendResolutionTest(unittest.TestCase):
    def test_supported_cutlass_contract_is_selected(self):
        actual = resolve_rms_norm_backend(
            "cutlass",
            torch.float16,
            [2048, 128, 2048],
        )
        self.assertEqual(actual, ("cutlass", None))

    def test_unsupported_contract_falls_back_with_reasons(self):
        backend, reason = resolve_rms_norm_backend(
            "cutlass",
            torch.bfloat16,
            [128, 4096, 64],
        )
        self.assertEqual(backend, "torch")
        self.assertIn("dtype=torch.bfloat16", reason)
        self.assertIn("hidden_sizes=[64, 4096]", reason)

    def test_torch_does_not_apply_cutlass_constraints(self):
        actual = resolve_rms_norm_backend(
            "torch",
            torch.bfloat16,
            [64, 4096],
        )
        self.assertEqual(actual, ("torch", None))

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be one of"):
            resolve_rms_norm_backend(
                "unknown",
                torch.float16,
                [128],
            )

    @patch("nanovllm.config.os.path.isdir", return_value=True)
    def test_config_rejects_unknown_backend(self, _isdir):
        with self.assertRaisesRegex(
            ValueError,
            'must be "torch" or "cutlass"',
        ):
            Config("/model", rms_norm_backend="unknown")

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
            rms_norm_backend="cutlass",
            enforce_eager=False,
        )
        self.assertEqual(config.rms_norm_backend, "cutlass")

    def test_configure_sets_every_rms_norm_module(self):
        model = nn.Sequential(
            RMSNorm(128),
            nn.Sequential(RMSNorm(2048)),
        )
        actual = configure_rms_norm_backend(
            model,
            "cutlass",
            torch.float16,
        )
        self.assertEqual(actual, ("cutlass", None))
        self.assertTrue(
            all(
                module.rms_norm_backend == "cutlass"
                for module in model.modules()
                if isinstance(module, RMSNorm)
            )
        )

    def test_configure_falls_back_for_entire_model(self):
        model = nn.Sequential(RMSNorm(128), RMSNorm(4096))
        backend, reason = configure_rms_norm_backend(
            model,
            "cutlass",
            torch.float16,
        )
        self.assertEqual(backend, "torch")
        self.assertIn("4096", reason)
        self.assertTrue(
            all(
                module.rms_norm_backend == "torch"
                for module in model.modules()
                if isinstance(module, RMSNorm)
            )
        )

    def test_benchmark_cli_records_requested_backend(self):
        args = build_parser().parse_args(
            ["--rms-norm-backend", "cutlass"]
        )
        config = config_from_args(args)
        self.assertEqual(config.rms_norm_backend, "cutlass")
        self.assertEqual(
            make_config_echo(config)["rms_norm_backend_requested"],
            "cutlass",
        )


class RMSNormBackendRoutingTest(unittest.TestCase):
    def test_regular_path_routes_to_cutlass(self):
        norm = RMSNorm(128)
        norm.rms_norm_backend = "cutlass"
        x = torch.zeros((2, 128))
        expected = torch.ones_like(x)

        with patch(
            "nanovllm.layers.layernorm._cutlass_rms_norm",
            return_value=expected,
        ) as cutlass:
            actual = norm(x)

        self.assertIs(actual, expected)
        cutlass.assert_called_once_with(x, norm.weight, norm.eps)

    def test_fused_path_routes_to_cutlass_outside_compiled_function(self):
        norm = RMSNorm(2048)
        norm.rms_norm_backend = "cutlass"
        x = torch.zeros((2, 2048))
        residual = torch.ones_like(x)
        expected = (torch.ones_like(x), residual)

        with patch(
            "nanovllm.layers.layernorm._cutlass_rms_norm",
            return_value=expected,
        ) as cutlass:
            actual = norm(x, residual)

        self.assertIs(actual, expected)
        cutlass.assert_called_once_with(
            x,
            norm.weight,
            norm.eps,
            residual,
        )

    def test_invalid_module_backend_fails_clearly(self):
        norm = RMSNorm(128)
        norm.rms_norm_backend = "unknown"
        with self.assertRaisesRegex(RuntimeError, "unknown RMSNorm backend"):
            norm(torch.zeros((1, 128)))
        with self.assertRaisesRegex(RuntimeError, "unknown RMSNorm backend"):
            norm(
                torch.zeros((1, 128)),
                torch.zeros((1, 128)),
            )


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA and the compiled CuTe kernel are required",
)
class RMSNormBackendCudaIntegrationTest(unittest.TestCase):
    def test_layer_matches_reference_for_regular_and_fused_paths(self):
        generator = torch.Generator(device="cuda")
        generator.manual_seed(20260909)
        x = torch.randn(
            (17, 2048),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        residual = torch.randn(
            x.shape,
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        norm = RMSNorm(2048).cuda().half()
        norm.weight.data.normal_(generator=generator)
        norm.rms_norm_backend = "cutlass"

        expected = rms_norm_reference(x, norm.weight, norm.eps)
        expected_add = add_rms_norm_reference(
            x,
            residual,
            norm.weight,
            norm.eps,
        )
        actual = norm(x)
        actual_add, actual_residual = norm(x, residual)
        torch.cuda.synchronize()

        torch.testing.assert_close(
            actual,
            expected,
            atol=2e-3,
            rtol=2e-3,
        )
        torch.testing.assert_close(
            actual_add,
            expected_add.normalized,
            atol=2e-3,
            rtol=2e-3,
        )
        torch.testing.assert_close(
            actual_residual,
            expected_add.residual,
            atol=0,
            rtol=0,
        )

    def test_qk_split_views_are_materialized_safely(self):
        generator = torch.Generator(device="cuda")
        generator.manual_seed(20260911)
        num_heads = 32
        num_kv_heads = 4
        head_dim = 128
        q_size = num_heads * head_dim
        kv_size = num_kv_heads * head_dim
        qkv = torch.randn(
            (5, q_size + 2 * kv_size),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        q, k, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = q.view(-1, num_heads, head_dim)
        k = k.view(-1, num_kv_heads, head_dim)
        self.assertFalse(q.is_contiguous())
        self.assertFalse(k.is_contiguous())

        norm = RMSNorm(head_dim).cuda().half()
        norm.weight.data.normal_(generator=generator)
        norm.rms_norm_backend = "cutlass"
        expected_q = rms_norm_reference(q, norm.weight, norm.eps)
        expected_k = rms_norm_reference(k, norm.weight, norm.eps)
        actual_q = norm(q)
        actual_k = norm(k)
        torch.cuda.synchronize()

        self.assertTrue(actual_q.is_contiguous())
        self.assertTrue(actual_k.is_contiguous())
        torch.testing.assert_close(
            actual_q,
            expected_q,
            atol=2e-3,
            rtol=2e-3,
        )
        torch.testing.assert_close(
            actual_k,
            expected_k,
            atol=2e-3,
            rtol=2e-3,
        )

        norm(q)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_q = norm(q)

        replay_qkv = torch.randn(
            qkv.shape,
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        replay_q = replay_qkv.split(
            [q_size, kv_size, kv_size],
            dim=-1,
        )[0].view(-1, num_heads, head_dim)
        qkv.copy_(replay_qkv)
        graph.replay()
        torch.cuda.synchronize()
        expected_replay_q = rms_norm_reference(
            replay_q,
            norm.weight,
            norm.eps,
        )
        torch.testing.assert_close(
            captured_q,
            expected_replay_q,
            atol=2e-3,
            rtol=2e-3,
        )

    def test_fused_path_is_cuda_graph_capturable(self):
        generator = torch.Generator(device="cuda")
        generator.manual_seed(20260910)
        static_x = torch.randn(
            (4, 2048),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        static_residual = torch.randn(
            static_x.shape,
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        norm = RMSNorm(2048).cuda().half()
        norm.weight.data.normal_(generator=generator)
        norm.rms_norm_backend = "cutlass"

        norm(static_x, static_residual)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured, captured_residual = norm(
                static_x,
                static_residual,
            )

        replay_x = torch.randn(
            static_x.shape,
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        replay_residual = torch.randn(
            static_residual.shape,
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        static_x.copy_(replay_x)
        static_residual.copy_(replay_residual)
        graph.replay()
        torch.cuda.synchronize()
        expected = add_rms_norm_reference(
            replay_x,
            replay_residual,
            norm.weight,
            norm.eps,
        )
        torch.testing.assert_close(
            captured,
            expected.normalized,
            atol=2e-3,
            rtol=2e-3,
        )
        torch.testing.assert_close(
            captured_residual,
            expected.residual,
            atol=0,
            rtol=0,
        )


if __name__ == "__main__":
    unittest.main()
