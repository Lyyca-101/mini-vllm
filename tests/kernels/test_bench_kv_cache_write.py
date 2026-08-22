import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from benchmarks.kernel_bench.bench_kv_cache_write import (
    REQUIRED_RESULT_FIELDS,
    KVCacheWriteCase,
    build_result,
    case_manifest,
    main,
    parse_args,
    selected_cases,
    validate_args,
)


class KVCacheWriteBenchmarkTest(unittest.TestCase):
    def test_default_grid_covers_decode_and_prefill(self):
        cases = selected_cases(parse_args([]))
        self.assertEqual(
            [case.num_tokens for case in cases],
            [1, 4, 16, 128, 512, 2048],
        )

    def test_manifest_records_real_cache_write_contract(self):
        manifest = case_manifest(
            parse_args(
                [
                    "--tokens", "4",
                    "--block-size", "16",
                    "--capacity-factor", "3",
                    "--phase", "triton",
                ]
            )
        )
        self.assertEqual(manifest[0]["num_kv_heads"], 4)
        self.assertEqual(manifest[0]["head_dim"], 128)
        self.assertEqual(manifest[0]["block_size"], 16)
        self.assertEqual(manifest[0]["num_blocks"], 1)
        self.assertEqual(manifest[0]["capacity"], 16)
        self.assertEqual(manifest[0]["key_token_stride"], 512)
        self.assertEqual(manifest[0]["value_token_stride"], 5120)
        self.assertEqual(manifest[0]["slot_distribution"], "random_unique")
        self.assertEqual(manifest[0]["phases"], ["triton"])

    def test_invalid_arguments_fail_clearly(self):
        for argv, message in (
            (["--tokens", "0"], "token counts"),
            (["--block-size", "0"], "block-size"),
            (["--capacity-factor", "0"], "capacity-factor"),
            (["--warmup-iters", "-1"], "warmup-iters"),
            (["--bench-iters", "0"], "bench-iters"),
            (["--device-index", "-1"], "device-index"),
        ):
            with self.subTest(argv=argv):
                with self.assertRaisesRegex(ValueError, message):
                    validate_args(parse_args(argv))

    def test_structured_result_contains_required_fields(self):
        result = build_result(
            case=KVCacheWriteCase(16, 256, 2),
            phase="cutlass_backend",
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[1.0, 2.0, 3.0],
            key_error=(0.0, 0.0),
            value_error=(0.0, 0.0),
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            git_commit="test-commit",
            git_dirty=True,
        )
        self.assertTrue(REQUIRED_RESULT_FIELDS <= result.keys())
        self.assertEqual(
            result["kernel_name"],
            "nanovllm_kv_cache_write_cute_backend",
        )
        self.assertEqual(result["shape"]["key_token_stride"], 512)
        self.assertEqual(result["shape"]["value_token_stride"], 5120)
        self.assertEqual(result["latency_avg_ms"], 2.0)
        self.assertEqual(result["throughput_tokens_per_s"], 8000.0)
        self.assertEqual(result["max_abs_error"], 0.0)
        self.assertIsNone(result["bandwidth_gb_per_s"])
        self.assertIsNone(result["tflops"])

    def test_list_cases_does_not_require_cuda(self):
        stdout = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stdout(stdout):
                return_code = main(["--tokens", "1", "--list-cases"])
        self.assertEqual(return_code, 0)
        self.assertIn(
            '"case_name": "t1_bs256_kv4_d128_float16"',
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
