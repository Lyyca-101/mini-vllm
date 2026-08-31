import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from bench import build_parser, config_from_args, make_config_echo
from nanovllm.config import Config
from nanovllm.models.qwen3_moe import GPTQLinearWeights
from nanovllm.models.qwen3_moe_cutlass import (
    Qwen3MoeCutlassBackend,
    select_auto_quant_gemm_backend,
)
from scripts.compare_qwen3_moe_model_backends import compare_results


def make_result(
    output_throughput,
    total_throughput,
    ttft,
    tpot,
    decode_step,
    completion_tokens,
):
    return {
        "metrics": {
            "throughput": {
                "output_tokens_per_s": output_throughput,
                "total_tokens_per_s": total_throughput,
            },
            "ttft": {"ttft_p50_s": ttft},
            "tpot": {"tpot_p50_s": tpot},
            "phase_stats": {
                "decode_step_time_p50_s": decode_step,
            },
        },
        "requests": [
            {
                "request_id": index,
                "completion_token_ids": tokens,
            }
            for index, tokens in enumerate(completion_tokens)
        ],
    }


class Qwen3MoeModelBackendComparisonTest(unittest.TestCase):
    def test_speedup_directions_and_token_equality(self):
        hybrid = make_result(10, 50, 0.4, 0.2, 0.1, [[1, 2], [3]])
        cutlass = make_result(15, 75, 0.2, 0.25, 0.2, [[1, 2], [3]])

        actual = compare_results(hybrid, cutlass)

        self.assertAlmostEqual(actual["speedups"]["output_tokens_per_s"], 1.5)
        self.assertAlmostEqual(actual["speedups"]["total_tokens_per_s"], 1.5)
        self.assertAlmostEqual(actual["speedups"]["ttft_p50_s"], 2.0)
        self.assertAlmostEqual(actual["speedups"]["tpot_p50_s"], 0.8)
        self.assertAlmostEqual(
            actual["speedups"]["decode_step_time_p50_s"],
            0.5,
        )
        self.assertTrue(actual["completion_token_ids_equal"])
        self.assertEqual(actual["matching_request_count"], 2)

    def test_token_mismatch_is_reported(self):
        hybrid = make_result(1, 1, 1, 1, 1, [[1], [2]])
        cutlass = make_result(1, 1, 1, 1, 1, [[1], [9]])

        actual = compare_results(hybrid, cutlass)

        self.assertFalse(actual["completion_token_ids_equal"])
        self.assertEqual(actual["matching_request_count"], 1)


class QuantGemmBackendConfigTest(unittest.TestCase):
    @patch("nanovllm.config.os.path.isdir", return_value=True)
    def test_config_rejects_unknown_quant_backend(self, _isdir):
        with self.assertRaisesRegex(
            ValueError,
            'must be "triton", "cutlass", "grouped", "auto", or None',
        ):
            Config("/model", quant_gemm_backend="unknown")

    @patch("nanovllm.config.AutoConfig.from_pretrained")
    @patch("nanovllm.config.os.path.isdir", return_value=True)
    def test_config_accepts_grouped_quant_backend(
        self,
        _isdir,
        from_pretrained,
    ):
        from_pretrained.return_value = SimpleNamespace(
            max_position_embeddings=4096
        )
        config = Config("/model", quant_gemm_backend="grouped")
        self.assertEqual(config.quant_gemm_backend, "grouped")

    @patch("nanovllm.config.AutoConfig.from_pretrained")
    @patch("nanovllm.config.os.path.isdir", return_value=True)
    def test_config_accepts_unset_quant_backend(
        self,
        _isdir,
        from_pretrained,
    ):
        from_pretrained.return_value = SimpleNamespace(
            max_position_embeddings=4096
        )

        config = Config("/model")

        self.assertIsNone(config.quant_gemm_backend)

    def test_benchmark_cli_defaults_to_per_model_backend(self):
        args = build_parser().parse_args([])

        self.assertIsNone(args.quant_gemm_backend)

    @patch("nanovllm.config.AutoConfig.from_pretrained")
    @patch("nanovllm.config.os.path.isdir", return_value=True)
    def test_config_accepts_auto_quant_backend(
        self,
        _isdir,
        from_pretrained,
    ):
        from_pretrained.return_value = SimpleNamespace(
            max_position_embeddings=4096
        )

        config = Config("/model", quant_gemm_backend="auto")

        self.assertEqual(config.quant_gemm_backend, "auto")

    def test_benchmark_cli_accepts_auto_quant_backend(self):
        args = build_parser().parse_args(
            ["--quant-gemm-backend", "auto"]
        )

        self.assertEqual(args.quant_gemm_backend, "auto")

    def test_benchmark_cli_records_model_ab_fields(self):
        args = build_parser().parse_args(
            [
                "--quant-gemm-backend",
                "triton",
                "--temperature",
                "0.00001",
                "--max-num-batched-tokens",
                "512",
                "--engine-max-num-seqs",
                "4",
                "--gpu-memory-utilization",
                "0.5",
            ]
        )
        config = config_from_args(args)
        echo = make_config_echo(config)

        self.assertEqual(config.quant_gemm_backend, "triton")
        self.assertEqual(echo["quant_gemm_backend_requested"], "triton")
        self.assertEqual(echo["max_num_batched_tokens"], 512)
        self.assertEqual(echo["engine_max_num_seqs"], 4)
        self.assertEqual(echo["gpu_memory_utilization"], 0.5)
        self.assertEqual(echo["temperature"], 1e-5)


class Qwen3MoeDenseQuantRoutingTest(unittest.TestCase):
    def setUp(self):
        tensors = [torch.zeros(1) for _ in range(4)]
        self.weights = GPTQLinearWeights(*tensors)
        self.x = torch.zeros((1, 1), dtype=torch.float16)
        self.expected = torch.ones((1, 1), dtype=torch.float32)

    @patch(
        "nanovllm.models.qwen3_moe_cutlass.w4a16_gptq_triton"
    )
    def test_triton_route(self, triton):
        triton.return_value = self.expected
        backend = Qwen3MoeCutlassBackend("triton")

        actual = backend._linear(self.x, self.weights)

        self.assertEqual(actual.dtype, self.x.dtype)
        triton.assert_called_once_with(self.x, *self.weights.as_tuple())

    @patch(
        "nanovllm.models.qwen3_moe_cutlass.w4a16_gptq_cutlass"
    )
    def test_cutlass_route(self, cutlass):
        cutlass.return_value = self.expected
        backend = Qwen3MoeCutlassBackend()

        actual = backend._linear(self.x, self.weights)

        self.assertEqual(actual.dtype, self.x.dtype)
        cutlass.assert_called_once_with(self.x, *self.weights.as_tuple())

    def test_unknown_route_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            'must be "triton", "cutlass", "grouped", or "auto"',
        ):
            Qwen3MoeCutlassBackend("unknown")

    def test_auto_route_accepts_backend(self):
        backend = Qwen3MoeCutlassBackend("auto")

        self.assertEqual(backend.quant_gemm_backend, "auto")

    @patch(
        "nanovllm.models.qwen3_moe_cutlass.w4a16_gptq_cutlass"
    )
    @patch(
        "nanovllm.models.qwen3_moe_cutlass.select_auto_quant_gemm_backend",
        return_value="cutlass",
    )
    def test_auto_route_passes_runtime_shape_to_selector(
        self,
        selector,
        cutlass,
    ):
        qweight = torch.zeros((1, 4096))
        weights = GPTQLinearWeights(
            qweight,
            *[torch.zeros(1) for _ in range(3)],
        )
        x = torch.zeros((32, 2048), dtype=torch.float16)
        cutlass.return_value = self.expected
        backend = Qwen3MoeCutlassBackend("auto")

        backend._linear(x, weights)

        selector.assert_called_once_with(32, 2048, 4096)
        cutlass.assert_called_once_with(x, *weights.as_tuple())

    def test_auto_route_uses_grouped_dense_for_attention_shapes(self):
        # The V7 grouped-kernel dense entry wins the whole M curve for the
        # attention projections, so the auto policy routes them at any M.
        cases = (
            (1, 2048, 4096, "grouped"),
            (512, 2048, 4096, "grouped"),
            (1, 2048, 512, "grouped"),
            (512, 2048, 512, "grouped"),
            (1, 4096, 2048, "grouped"),
            (512, 4096, 2048, "grouped"),
        )
        for m, k, n, expected in cases:
            with self.subTest(m=m, k=k, n=n):
                self.assertEqual(
                    select_auto_quant_gemm_backend(m, k, n),
                    expected,
                )

    @patch(
        "nanovllm.models.qwen3_moe_cutlass.cutlass_grouped_w4a16_dense"
    )
    def test_grouped_route_uses_dense_entry(self, grouped_dense):
        grouped_dense.return_value = self.expected
        backend = Qwen3MoeCutlassBackend("grouped")

        actual = backend._linear(self.x, self.weights)

        self.assertEqual(actual.dtype, self.x.dtype)
        grouped_dense.assert_called_once_with(
            self.x, *self.weights.as_tuple()
        )

    def test_auto_route_falls_back_to_triton_for_unknown_shape(self):
        self.assertEqual(
            select_auto_quant_gemm_backend(512, 1024, 1024),
            "triton",
        )

if __name__ == "__main__":
    unittest.main()
