import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from benchmarks.kernel_bench.bench_moe_router import (
    REQUIRED_RESULT_FIELDS,
    RouterCase,
    build_result,
    case_manifest,
    main,
    parse_args,
    selected_cases,
    validate_args,
)


class MoeRouterBenchmarkTest(unittest.TestCase):
    def test_default_grid_covers_decode_and_prefill_tokens(self):
        cases = selected_cases(parse_args([]))
        self.assertEqual(
            [case.num_tokens for case in cases],
            [1, 4, 16, 128, 512, 2048, 4096],
        )
        self.assertTrue(
            all(case.dtype_name == "float16" for case in cases)
        )

    def test_manifest_records_real_qwen3_router_shape(self):
        manifest = case_manifest(
            parse_args(["--tokens", "4", "--dtype", "bfloat16"])
        )
        self.assertEqual(
            manifest,
            [
                {
                    "case_name": "t4_bfloat16",
                    "num_tokens": 4,
                    "hidden_size": 2048,
                    "num_experts": 128,
                    "top_k": 8,
                    "dtype": "bfloat16",
                    "normalize_topk": True,
                    "synthetic_router_weight_std": 0.0625,
                }
            ],
        )

    def test_invalid_arguments_fail_clearly(self):
        for argv, message in (
            (["--tokens", "0"], "token counts"),
            (["--warmup-iters", "-1"], "warmup-iters"),
            (["--bench-iters", "0"], "bench-iters"),
            (["--device-index", "-1"], "device-index"),
            (["--atol", "nan"], "atol"),
            (["--rtol", "-1"], "rtol"),
        ):
            with self.subTest(argv=argv):
                with self.assertRaisesRegex(ValueError, message):
                    validate_args(parse_args(argv))

    def test_structured_result_contains_required_fields(self):
        result = build_result(
            case=RouterCase(16, "float16"),
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[1.0, 2.0, 3.0],
            max_abs_error=0.001,
            mean_abs_error=0.0001,
            set_match_rate=1.0,
            order_match_rate=1.0,
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertTrue(REQUIRED_RESULT_FIELDS <= result.keys())
        self.assertEqual(
            result["kernel_name"],
            "pytorch_qwen3_moe_router_reference",
        )
        self.assertEqual(
            result["shape"],
            {
                "T": 16,
                "H": 2048,
                "E": 128,
                "top_k": 8,
                "normalize_topk": True,
            },
        )
        self.assertEqual(result["latency_avg_ms"], 2.0)
        self.assertEqual(result["throughput_tokens_per_s"], 8000.0)
        self.assertGreater(result["tflops"], 0.0)
        self.assertIsNone(result["bandwidth_gb_per_s"])
        self.assertEqual(result["topk_set_match_rate"], 1.0)
        self.assertEqual(result["topk_order_match_rate"], 1.0)
        self.assertEqual(
            result["synthetic_router_weight_std"],
            0.0625,
        )

    def test_list_cases_does_not_require_cuda(self):
        stdout = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stdout(stdout):
                return_code = main(
                    [
                        "--tokens",
                        "1",
                        "128",
                        "--dtype",
                        "float16",
                        "--list-cases",
                    ]
                )
        self.assertEqual(return_code, 0)
        self.assertIn('"case_name": "t1_float16"', stdout.getvalue())
        self.assertIn('"case_name": "t128_float16"', stdout.getvalue())

    def test_missing_cuda_fails_clearly(self):
        stderr = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stderr(stderr):
                return_code = main(["--tokens", "1"])
        self.assertEqual(return_code, 2)
        self.assertIn("CUDA is required", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
