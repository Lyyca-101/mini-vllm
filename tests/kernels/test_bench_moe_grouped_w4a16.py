import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from benchmarks.kernel_bench.bench_moe_grouped_w4a16 import (
    REQUIRED_RESULT_FIELDS,
    GroupedW4A16Case,
    build_result,
    case_manifest,
    grouped_w4a16_useful_bytes,
    main,
    parse_args,
    percentile,
    selected_cases,
    validate_args,
)


class MoeGroupedW4A16BenchmarkTest(unittest.TestCase):
    def test_default_manifest_covers_qwen3_grid(self):
        cases = selected_cases(parse_args([]))
        self.assertEqual(len(cases), 8)
        self.assertEqual(
            {(case.num_tokens, case.routing_distribution) for case in cases},
            {
                (tokens, routing)
                for tokens in (128, 512, 2048, 4096)
                for routing in ("uniform", "skewed")
            },
        )

    def test_manifest_records_gptq_expert_projection_shape(self):
        manifest = case_manifest(
            parse_args(["--tokens", "512", "--routing", "skewed"])
        )
        self.assertEqual(
            manifest,
            [
                {
                    "case_name": "t512_skewed",
                    "num_tokens": 512,
                    "assignments": 4096,
                    "routing_distribution": "skewed",
                    "num_experts": 128,
                    "K": 2048,
                    "N": 768,
                    "group_size": 128,
                }
            ],
        )

    def test_manifest_records_down_projection_shape(self):
        manifest = case_manifest(
            parse_args(
                [
                    "--tokens",
                    "512",
                    "--routing",
                    "skewed",
                    "--projection",
                    "down",
                ]
            )
        )
        self.assertEqual(
            manifest,
            [
                {
                    "case_name": "down_t512_skewed",
                    "num_tokens": 512,
                    "assignments": 4096,
                    "routing_distribution": "skewed",
                    "num_experts": 128,
                    "K": 768,
                    "N": 2048,
                    "group_size": 128,
                }
            ],
        )

    def test_invalid_arguments_fail_clearly(self):
        for argv, message in (
            (["--tokens", "0"], "token counts"),
            (["--warmup-iters", "-1"], "warmup-iters"),
            (["--bench-iters", "0"], "bench-iters"),
            (["--device-index", "-1"], "device-index"),
            (
                ["--projection", "down", "--phase", "predequantized"],
                "only supports gate_up",
            ),
        ):
            with self.subTest(argv=argv):
                with self.assertRaisesRegex(ValueError, message):
                    validate_args(parse_args(argv))

    def test_percentile_uses_linear_interpolation(self):
        values = [1.0, 2.0, 3.0]
        self.assertEqual(percentile(values, 0.50), 2.0)
        self.assertAlmostEqual(percentile(values, 0.90), 2.8)
        self.assertAlmostEqual(percentile(values, 0.99), 2.98)

    def test_useful_bytes_matches_gptq_layout(self):
        # One gate_up expert: qweight (2048/8)x768 int32 + qzeros 16x96
        # int32 + scales 16x768 fp16 + g_idx 2048 int32.
        per_expert = 256 * 768 * 4 + 16 * 96 * 4 + 16 * 768 * 2 + 2048 * 4
        self.assertEqual(
            grouped_w4a16_useful_bytes(1, 0, 2048, 768),
            per_expert,
        )
        # Activations add assignments x (K + N) fp16 bytes.
        self.assertEqual(
            grouped_w4a16_useful_bytes(1, 8, 2048, 768),
            per_expert + 8 * (2048 + 768) * 2,
        )
        # Bytes scale linearly with active experts; inactive experts cost
        # nothing in the useful-traffic model.
        self.assertEqual(
            grouped_w4a16_useful_bytes(32, 256, 2048, 768),
            32 * per_expert + 256 * (2048 + 768) * 2,
        )
        # The down projection has the same weight volume with K/N swapped
        # except the g_idx row, which scales with K.
        down_per_expert = (
            96 * 2048 * 4 + 6 * 256 * 4 + 6 * 2048 * 2 + 768 * 4
        )
        self.assertEqual(
            grouped_w4a16_useful_bytes(1, 0, 768, 2048),
            down_per_expert,
        )

    def test_structured_result_contains_required_fields(self):
        result = build_result(
            phase="grouped",
            case=GroupedW4A16Case(512, "skewed"),
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[1.0, 2.0, 3.0],
            active_experts=64,
            min_expert_tokens=1,
            max_expert_tokens=128,
            max_abs_error=0.001,
            mean_abs_error=0.0001,
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
            achieved_read_bandwidth_gb_per_s=1500.0,
        )
        self.assertTrue(REQUIRED_RESULT_FIELDS <= result.keys())
        self.assertEqual(result["shape"]["assignments"], 4096)
        self.assertEqual(result["shape"]["K"], 2048)
        self.assertEqual(result["shape"]["N"], 768)
        self.assertEqual(result["shape"]["group_size"], 128)
        self.assertEqual(result["latency_avg_ms"], 2.0)
        self.assertEqual(result["throughput_tokens_per_s"], 256000.0)
        self.assertEqual(
            result["throughput_assignments_per_s"],
            2048000.0,
        )
        # 64 active experts x ~819,712 weight bytes + activations over 2ms.
        expected_bytes = grouped_w4a16_useful_bytes(64, 4096, 2048, 768)
        self.assertEqual(result["useful_bytes"], expected_bytes)
        self.assertAlmostEqual(
            result["bandwidth_gb_per_s"],
            expected_bytes / 2e-3 / 1e9,
        )
        self.assertAlmostEqual(
            result["bandwidth_pct_of_achieved_read"],
            result["bandwidth_gb_per_s"] / 1500.0 * 100.0,
        )
        self.assertGreater(result["tflops"], 0.0)
        self.assertEqual(
            result["kernel_name"],
            "cutlass_moe_grouped_w4a16_v5",
        )
        self.assertEqual(result["max_abs_error"], 0.001)

        down = build_result(
            phase="grouped",
            case=GroupedW4A16Case(512, "skewed", "down"),
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[1.0, 2.0, 3.0],
            active_experts=64,
            min_expert_tokens=1,
            max_expert_tokens=128,
            max_abs_error=0.001,
            mean_abs_error=0.0001,
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertEqual(
            down["kernel_name"],
            "cutlass_moe_grouped_w4a16_down_v3",
        )
        self.assertEqual(down["shape"]["K"], 768)
        self.assertEqual(down["shape"]["N"], 2048)
        self.assertEqual(down["projection"], "down")
        # Without a measured yardstick the percentage stays null instead of
        # being fabricated.
        self.assertIsNone(down["bandwidth_pct_of_achieved_read"])

        predequantized = build_result(
            phase="predequantized",
            case=GroupedW4A16Case(512, "skewed"),
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[1.0, 2.0, 3.0],
            active_experts=64,
            min_expert_tokens=1,
            max_expert_tokens=128,
            max_abs_error=0.001,
            mean_abs_error=0.0001,
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertEqual(
            predequantized["kernel_name"],
            "cute_moe_grouped_predequantized_ablation_v0",
        )
        self.assertEqual(
            predequantized["dtype"],
            "predequantized_float16",
        )

    def test_list_cases_does_not_require_cuda(self):
        stdout = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stdout(stdout):
                return_code = main(
                    [
                        "--tokens",
                        "128",
                        "--routing",
                        "uniform",
                        "--list-cases",
                    ]
                )
        self.assertEqual(return_code, 0)
        self.assertIn('"case_name": "t128_uniform"', stdout.getvalue())

    def test_missing_cuda_fails_clearly(self):
        stderr = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stderr(stderr):
                return_code = main(["--tokens", "128"])
        self.assertEqual(return_code, 2)
        self.assertIn("CUDA is required", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
