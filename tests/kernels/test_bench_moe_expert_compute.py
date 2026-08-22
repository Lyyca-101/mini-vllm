import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from benchmarks.kernel_bench.bench_moe_expert_compute import (
    REQUIRED_RESULT_FIELDS,
    ExpertComputeCase,
    build_result,
    case_manifest,
    main,
    parse_args,
    phase_flops,
    selected_cases,
    validate_args,
)


class MoeExpertComputeBenchmarkTest(unittest.TestCase):
    def test_default_grid_covers_qwen3_routing_cases(self):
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

    def test_manifest_records_full_expert_shape(self):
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
                    "hidden_size": 2048,
                    "intermediate_size": 768,
                    "top_k": 8,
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
        ):
            with self.subTest(argv=argv):
                with self.assertRaisesRegex(ValueError, message):
                    validate_args(parse_args(argv))

    def test_phase_flops_cover_three_expert_projections(self):
        assignments = 1024
        down = phase_flops("down", assignments)
        self.assertEqual(phase_flops("gate_up", assignments), 2 * down)
        self.assertEqual(
            phase_flops("gate_up_swiglu", assignments),
            2 * down,
        )
        self.assertEqual(
            phase_flops("fused_gate_up_swiglu", assignments),
            2 * down,
        )
        self.assertEqual(
            phase_flops("staged_gate_up_swiglu", assignments),
            2 * down,
        )
        self.assertEqual(phase_flops("full", assignments), 3 * down)
        self.assertEqual(phase_flops("fused_full", assignments), 3 * down)
        self.assertEqual(
            phase_flops("per_expert_full", assignments),
            3 * down,
        )
        self.assertIsNone(phase_flops("swiglu", assignments))

    def test_structured_result_contains_required_fields(self):
        result = build_result(
            phase="full",
            case=ExpertComputeCase(512, "skewed"),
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
        self.assertTrue(REQUIRED_RESULT_FIELDS <= result.keys())
        self.assertEqual(
            result["kernel_name"],
            "cutlass_moe_grouped_w4a16_expert_v1",
        )
        self.assertEqual(result["shape"]["assignments"], 4096)
        self.assertEqual(result["shape"]["H"], 2048)
        self.assertEqual(result["shape"]["I"], 768)
        self.assertEqual(result["latency_avg_ms"], 2.0)
        self.assertGreater(result["tflops"], 0.0)
        self.assertEqual(result["max_abs_error"], 0.001)

        swiglu = build_result(
            phase="swiglu",
            case=ExpertComputeCase(512, "skewed"),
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
        self.assertIsNone(swiglu["tflops"])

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
        self.assertIn(
            "\"case_name\": \"t128_uniform\"",
            stdout.getvalue(),
        )

    def test_missing_cuda_fails_clearly(self):
        stderr = io.StringIO()
        with patch("torch.cuda.is_available", return_value=False):
            with redirect_stderr(stderr):
                return_code = main(["--tokens", "128"])
        self.assertEqual(return_code, 2)
        self.assertIn("CUDA is required", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
