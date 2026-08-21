import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from benchmarks.kernel_bench.bench_rms_norm import (
    REQUIRED_RESULT_FIELDS,
    RMSNormCase,
    build_result,
    case_manifest,
    main,
    parse_args,
    selected_cases,
    validate_args,
)


class RMSNormBenchmarkTest(unittest.TestCase):
    def test_default_grid_covers_qk_hidden_decode_and_prefill(self):
        cases = selected_cases(parse_args([]))
        self.assertEqual(len(cases), 12)
        self.assertEqual(
            sorted({case.num_tokens for case in cases}),
            [1, 4, 16, 128, 512, 2048],
        )
        self.assertEqual(
            sorted({case.hidden_size for case in cases}),
            [128, 2048],
        )
        self.assertTrue(
            all(case.dtype_name == "float16" for case in cases)
        )

    def test_manifest_records_selected_contract(self):
        manifest = case_manifest(
            parse_args(
                [
                    "--tokens",
                    "4",
                    "--hidden-size",
                    "2048",
                    "--dtype",
                    "bfloat16",
                    "--phase",
                    "add_rms",
                ]
            )
        )
        self.assertEqual(
            manifest,
            [
                {
                    "case_name": "t4_h2048_bfloat16",
                    "num_tokens": 4,
                    "hidden_size": 2048,
                    "dtype": "bfloat16",
                    "eps": 1e-6,
                    "phases": ["add_rms"],
                }
            ],
        )

    def test_invalid_arguments_fail_clearly(self):
        for argv, message in (
            (["--tokens", "0"], "token counts"),
            (["--hidden-size", "0"], "hidden sizes"),
            (["--eps", "0"], "eps"),
            (["--eps", "nan"], "eps"),
            (["--warmup-iters", "-1"], "warmup-iters"),
            (["--bench-iters", "0"], "bench-iters"),
            (["--device-index", "-1"], "device-index"),
            (["--atol", "nan"], "atol"),
            (["--rtol", "-1"], "rtol"),
            (
                [
                    "--dtype", "bfloat16",
                    "--phase", "cutlass_rms",
                ],
                "float16",
            ),
            (
                [
                    "--hidden-size", "64",
                    "--phase", "cutlass_add_rms",
                ],
                "H=128 or H=2048",
            ),
        ):
            with self.subTest(argv=argv):
                with self.assertRaisesRegex(ValueError, message):
                    validate_args(parse_args(argv))

    def test_structured_result_contains_required_fields(self):
        result = build_result(
            case=RMSNormCase(16, 2048, "float16"),
            phase="add_rms",
            eps=1e-6,
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[1.0, 2.0, 3.0],
            max_abs_error=0.001,
            mean_abs_error=0.0001,
            residual_max_abs_error=0.0,
            residual_mean_abs_error=0.0,
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertTrue(REQUIRED_RESULT_FIELDS <= result.keys())
        self.assertEqual(
            result["kernel_name"],
            "pytorch_add_rms_norm_reference",
        )
        self.assertEqual(result["shape"], {"T": 16, "H": 2048})
        self.assertEqual(result["latency_avg_ms"], 2.0)
        self.assertEqual(result["throughput_tokens_per_s"], 8000.0)
        self.assertIsNone(result["bandwidth_gb_per_s"])
        self.assertIsNone(result["tflops"])


    def test_cutlass_result_records_v0_implementation(self):
        result = build_result(
            case=RMSNormCase(1, 128, "float16"),
            phase="cutlass_rms",
            eps=1e-6,
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[0.01, 0.02, 0.03],
            max_abs_error=0.001,
            mean_abs_error=0.0001,
            residual_max_abs_error=0.0,
            residual_mean_abs_error=0.0,
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertEqual(
            result["kernel_name"],
            "cute_rms_norm_fp16_v0",
        )
        self.assertEqual(result["implementation"], "cute_cuda")
    def test_list_cases_does_not_require_cuda(self):
        stdout = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stdout(stdout):
                return_code = main(
                    [
                        "--tokens",
                        "1",
                        "--hidden-size",
                        "128",
                        "--list-cases",
                    ]
                )
        self.assertEqual(return_code, 0)
        self.assertIn(
            '"case_name": "t1_h128_float16"',
            stdout.getvalue(),
        )

    def test_missing_cuda_fails_clearly(self):
        stderr = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stderr(stderr):
                return_code = main(
                    ["--tokens", "1", "--hidden-size", "128"]
                )
        self.assertEqual(return_code, 2)
        self.assertIn("CUDA is required", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
