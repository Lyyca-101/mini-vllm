import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from benchmarks.kernel_bench.bench_paged_decode_attention import (
    HEAD_DIM,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    REQUIRED_RESULT_FIELDS,
    PagedDecodeCase,
    build_result,
    case_manifest,
    main,
    parse_args,
    percentile,
    selected_cases,
    validate_args,
)
from kernels.attention.cutlass_paged_decode_loader import (
    _extension_name,
)


class PagedDecodeAttentionBenchmarkTest(unittest.TestCase):
    def test_default_manifest_covers_qwen3_decode_grid(self):
        args = parse_args([])
        cases = selected_cases(args)

        self.assertEqual(len(cases), 25)
        self.assertEqual(
            {(case.batch, case.context_len) for case in cases},
            {
                (batch, context)
                for batch in (1, 4, 8, 16, 32)
                for context in (128, 512, 2048, 4096, 8192)
            },
        )
        self.assertTrue(all(case.block_size == 256 for case in cases))

    def test_manifest_records_fixed_qwen3_head_shape(self):
        manifest = case_manifest(
            parse_args(["--batch", "4", "--context-len", "512"])
        )

        self.assertEqual(
            manifest,
            [
                {
                    "case_name": "b4_ctx512",
                    "batch": 4,
                    "context_len": 512,
                    "block_size": 256,
                    "num_q_heads": NUM_Q_HEADS,
                    "num_kv_heads": NUM_KV_HEADS,
                    "head_dim": HEAD_DIM,
                }
            ],
        )

    def test_invalid_dimensions_fail_clearly(self):
        for argv, message in (
            (["--batch", "0"], "batch sizes"),
            (["--context-len", "0"], "context lengths"),
            (["--block-size", "0"], "block-size"),
            (["--bench-iters", "0"], "bench-iters"),
        ):
            with self.subTest(argv=argv):
                with self.assertRaisesRegex(ValueError, message):
                    validate_args(parse_args(argv))

    def test_extension_name_isolated_by_torch_version(self):
        import torch

        expected_tag = "".join(
            character if character.isalnum() else "_"
            for character in torch.__version__
        )
        self.assertTrue(_extension_name().endswith(expected_tag))

    def test_percentile_uses_linear_interpolation(self):
        values = [1.0, 2.0, 3.0]
        self.assertEqual(percentile(values, 0.50), 2.0)
        self.assertAlmostEqual(percentile(values, 0.90), 2.8)
        self.assertAlmostEqual(percentile(values, 0.99), 2.98)

    def test_structured_result_contains_required_fields(self):
        result = build_result(
            phase="cutlass",
            case=PagedDecodeCase(batch=4, context_len=512, block_size=256),
            warmup_iters=2,
            bench_iters=3,
            latencies_ms=[1.0, 2.0, 3.0],
            max_abs_error=0.001,
            mean_abs_error=0.0001,
            device_name="test-device",
            torch_version="test-torch",
            cuda_version="test-cuda",
            flash_attn_version="test-flash",
            git_commit="test-commit",
            git_dirty=True,
        )

        self.assertTrue(REQUIRED_RESULT_FIELDS <= result.keys())
        self.assertEqual(
            result["shape"],
            {
                "B": 4,
                "Hq": 32,
                "Hkv": 4,
                "D": 128,
                "context_len": 512,
                "block_size": 256,
            },
        )
        self.assertEqual(result["latency_avg_ms"], 2.0)
        self.assertEqual(result["throughput_tokens_per_s"], 2000.0)
        self.assertIsNone(result["bandwidth_gb_per_s"])
        self.assertGreater(result["tflops"], 0.0)
        self.assertEqual(result["max_abs_error"], 0.001)
        self.assertEqual(
            result["kernel_name"], "cutlass_paged_decode_v1g_adaptive_partition"
        )

    def test_list_cases_does_not_require_cuda(self):
        stdout = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stdout(stdout):
                return_code = main(
                    ["--batch", "1", "--context-len", "128", "--list-cases"]
                )

        self.assertEqual(return_code, 0)
        self.assertIn('"case_name": "b1_ctx128"', stdout.getvalue())

    def test_missing_cuda_fails_clearly(self):
        stderr = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stderr(stderr):
                return_code = main(["--batch", "1", "--context-len", "128"])

        self.assertEqual(return_code, 2)
        self.assertIn("CUDA is required", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
