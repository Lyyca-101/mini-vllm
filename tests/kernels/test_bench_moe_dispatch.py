import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from benchmarks.kernel_bench.bench_moe_dispatch import (
    REQUIRED_RESULT_FIELDS,
    MoeCase,
    build_result,
    case_manifest,
    main,
    parse_args,
    percentile,
    selected_cases,
    validate_args,
)


class MoeDispatchBenchmarkTest(unittest.TestCase):
    def test_default_manifest_covers_qwen3_grid(self):
        args = parse_args([])
        cases = selected_cases(args)
        self.assertEqual(len(cases), 8)
        self.assertEqual(
            {(case.num_tokens, case.routing_distribution) for case in cases},
            {
                (tokens, routing)
                for tokens in (128, 512, 2048, 4096)
                for routing in ("uniform", "skewed")
            },
        )

    def test_manifest_records_fixed_qwen3_shape(self):
        manifest = case_manifest(
            parse_args(["--tokens", "512", "--routing", "skewed"])
        )
        self.assertEqual(
            manifest,
            [
                {
                    "case_name": "t512_skewed",
                    "num_tokens": 512,
                    "routing_distribution": "skewed",
                    "hidden_size": 2048,
                    "num_experts": 128,
                    "top_k": 8,
                }
            ],
        )

    def test_invalid_arguments_fail_clearly(self):
        for argv, message in (
            (["--tokens", "0"], "token counts"),
            (["--warmup-iters", "-1"], "warmup-iters"),
            (["--bench-iters", "0"], "bench-iters"),
            (["--device-index", "-1"], "device-index"),
        ):
            with self.subTest(argv=argv):
                with self.assertRaisesRegex(ValueError, message):
                    validate_args(parse_args(argv))

    def test_percentile_uses_linear_interpolation(self):
        values = [1.0, 2.0, 3.0]
        self.assertEqual(percentile(values, 0.50), 2.0)
        self.assertAlmostEqual(percentile(values, 0.90), 2.8)
        self.assertAlmostEqual(percentile(values, 0.99), 2.98)

    def test_structured_result_contains_required_fields(self):
        result = build_result(
            phase="cutlass_combine",
            case=MoeCase(512, "skewed"),
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[1.0, 2.0, 3.0],
            hot_expert_fraction=0.75,
            max_abs_error=0.001,
            mean_abs_error=0.0001,
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertTrue(REQUIRED_RESULT_FIELDS <= result.keys())
        self.assertEqual(
            result["shape"],
            {
                "T": 512,
                "H": 2048,
                "E": 128,
                "top_k": 8,
                "routing": "skewed",
            },
        )
        self.assertEqual(result["latency_avg_ms"], 2.0)
        self.assertEqual(result["throughput_tokens_per_s"], 256000.0)
        self.assertIsNone(result["bandwidth_gb_per_s"])
        self.assertGreater(result["tflops"], 0.0)
        self.assertEqual(result["max_abs_error"], 0.001)
        self.assertEqual(result["kernel_name"], "cutlass_moe_combine_v0")

    def test_dispatch_result_has_dispatch_reference_and_no_tflops(self):
        result = build_result(
            phase="cutlass_dispatch",
            case=MoeCase(128, "uniform"),
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[0.05, 0.06, 0.07],
            hot_expert_fraction=0.1,
            max_abs_error=0.0,
            mean_abs_error=0.0,
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertEqual(result["kernel_name"], "cutlass_moe_dispatch_v0")
        self.assertEqual(result["reference"], "moe_dispatch_reference")
        self.assertIsNone(result["tflops"])

    def test_list_cases_does_not_require_cuda(self):
        stdout = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stdout(stdout):
                return_code = main(
                    ["--tokens", "128", "--routing", "uniform", "--list-cases"]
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
