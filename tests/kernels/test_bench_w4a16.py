import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from benchmarks.kernel_bench.bench_w4a16 import (
    CASES,
    REQUIRED_RESULT_FIELDS,
    W4A16Case,
    build_result,
    main,
    parse_args,
    percentile,
    validate_args,
)


class W4A16BenchmarkTest(unittest.TestCase):
    def test_real_qwen3_case_manifest(self):
        expected = {
            "q_proj": (2048, 4096),
            "kv_proj": (2048, 512),
            "o_proj": (4096, 2048),
            "expert_gate_up": (2048, 768),
            "expert_down": (768, 2048),
        }
        self.assertEqual(
            {name: (case.K, case.N) for name, case in CASES.items()},
            expected,
        )

    def test_percentile_uses_linear_interpolation(self):
        values = [1.0, 2.0, 3.0]
        self.assertEqual(percentile(values, 0.50), 2.0)
        self.assertAlmostEqual(percentile(values, 0.90), 2.8)
        self.assertAlmostEqual(percentile(values, 0.99), 2.98)

    def test_structured_result_contains_required_fields(self):
        result = build_result(
            phase="end_to_end",
            case=W4A16Case("test", K=16, N=24),
            M=4,
            dtype_name="float16",
            group_size=8,
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[1.0, 2.0, 3.0],
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertTrue(REQUIRED_RESULT_FIELDS <= result.keys())
        self.assertEqual(
            result["shape"],
            {"M": 4, "N": 24, "K": 16, "group_size": 8},
        )
        self.assertEqual(result["latency_avg_ms"], 2.0)
        self.assertEqual(result["throughput_tokens_per_s"], 2000.0)
        self.assertIsNone(result["bandwidth_gb_per_s"])

    def test_triton_phase_is_counted_as_fused_gemm(self):
        result = build_result(
            phase="triton",
            case=W4A16Case("test", K=128, N=256),
            M=4,
            dtype_name="float16",
            group_size=128,
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[0.5, 0.5, 0.5],
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertEqual(result["kernel_name"], "triton_w4a16_gptq")
        self.assertEqual(result["throughput_tokens_per_s"], 8000.0)
        self.assertIsNotNone(result["tflops"])

    def test_triton_phase_rejects_bfloat16_clearly(self):
        args = parse_args(
            ["--phase", "triton", "--dtype", "bfloat16"]
        )
        with self.assertRaisesRegex(ValueError, "only float16"):
            validate_args(args)

    def test_cutlass_phase_is_counted_as_fused_gemm(self):
        result = build_result(
            phase="cutlass",
            case=W4A16Case("test", K=128, N=256),
            M=4,
            dtype_name="float16",
            group_size=128,
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[0.5, 0.5, 0.5],
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertEqual(result["kernel_name"], "w4a16_cutlass_gptq")
        self.assertEqual(result["throughput_tokens_per_s"], 8000.0)
        self.assertIsNotNone(result["tflops"])

    def test_cutlass_phase_rejects_bfloat16_clearly(self):
        args = parse_args(
            ["--phase", "cutlass", "--dtype", "bfloat16"]
        )
        with self.assertRaisesRegex(ValueError, "only float16"):
            validate_args(args)

    def test_list_cases_does_not_require_cuda(self):
        stdout = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stdout(stdout):
                return_code = main(["--list-cases"])

        self.assertEqual(return_code, 0)
        self.assertIn('"case_name": "q_proj"', stdout.getvalue())

    def test_missing_cuda_fails_clearly(self):
        stderr = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stderr(stderr):
                return_code = main(["--case", "q_proj", "--m", "1"])

        self.assertEqual(return_code, 2)
        self.assertIn("CUDA is required", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
