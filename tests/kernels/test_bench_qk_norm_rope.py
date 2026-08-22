import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from benchmarks.kernel_bench.bench_qk_norm_rope import (
    REQUIRED_RESULT_FIELDS,
    QKNormRoPECase,
    build_result,
    case_manifest,
    main,
    parse_args,
    selected_cases,
    validate_args,
)


class QKNormRoPEBenchmarkTest(unittest.TestCase):
    def test_default_grid_covers_decode_and_prefill(self):
        cases = selected_cases(parse_args([]))
        self.assertEqual(
            [case.num_tokens for case in cases],
            [1, 4, 16, 128, 512, 2048],
        )

    def test_manifest_records_real_qkv_split_contract(self):
        manifest = case_manifest(
            parse_args(
                [
                    "--tokens", "4",
                    "--phase", "cutlass_norm",
                    "--max-position", "8192",
                ]
            )
        )
        self.assertEqual(manifest[0]["num_query_heads"], 32)
        self.assertEqual(manifest[0]["num_kv_heads"], 4)
        self.assertEqual(manifest[0]["head_dim"], 128)
        self.assertEqual(manifest[0]["qkv_row_stride"], 5120)
        self.assertEqual(manifest[0]["input_layout"], "qkv_split_view")
        self.assertEqual(manifest[0]["max_position"], 8192)
        self.assertEqual(manifest[0]["phases"], ["cutlass_norm"])

    def test_invalid_arguments_fail_clearly(self):
        for argv, message in (
            (["--tokens", "0"], "token counts"),
            (["--max-position", "0"], "max-position"),
            (["--rope-base", "nan"], "rope-base"),
            (["--eps", "0"], "eps"),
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
            case=QKNormRoPECase(16),
            phase="cutlass_backend",
            eps=1e-6,
            max_position=4096,
            rope_base=1_000_000.0,
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[1.0, 2.0, 3.0],
            query_error=(0.001, 0.0001),
            key_error=(0.002, 0.0002),
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertTrue(REQUIRED_RESULT_FIELDS <= result.keys())
        self.assertEqual(
            result["kernel_name"],
            "nanovllm_qk_norm_rope_cute_backend",
        )
        self.assertEqual(result["shape"]["qkv_row_stride"], 5120)
        self.assertEqual(result["latency_avg_ms"], 2.0)
        self.assertEqual(result["throughput_tokens_per_s"], 8000.0)
        self.assertEqual(result["max_abs_error"], 0.002)
        self.assertEqual(
            result["implementation"],
            "nanovllm_cute_backend",
        )
        self.assertIsNone(result["bandwidth_gb_per_s"])
        self.assertIsNone(result["tflops"])

    def test_list_cases_does_not_require_cuda(self):
        stdout = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stdout(stdout):
                return_code = main(["--tokens", "1", "--list-cases"])
        self.assertEqual(return_code, 0)
        self.assertIn(
            '\"case_name\": \"t1_q32_kv4_d128_float16\"',
            stdout.getvalue(),
        )

    def test_missing_cuda_fails_clearly(self):
        stderr = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stderr(stderr):
                return_code = main(["--tokens", "1"])
        self.assertEqual(return_code, 2)
        self.assertIn("CUDA is required", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
