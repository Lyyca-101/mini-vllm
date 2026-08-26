import argparse
import unittest
from pathlib import Path

from scripts.benchmark_qwen3_moe_backend_matrix import (
    AXIS_COMPARISONS,
    MATRIX_PROFILES,
    aggregate_profile_runs,
    compare_completion_tokens,
    compare_profile_summaries,
    paired_axis_speedups,
    rotated_profile_order,
    validate_args,
)


def make_result(scale, tokens=None):
    return {
        "metrics": {
            "throughput": {
                "output_tokens_per_s": 10.0 * scale,
                "total_tokens_per_s": 20.0 * scale,
            },
            "ttft": {"ttft_p50_s": 4.0 / scale},
            "tpot": {"tpot_p50_s": 2.0 / scale},
            "phase_stats": {
                "decode_step_time_p50_s": 1.0 / scale,
                "prefill_only_wall_time_s": 4.0 / scale,
                "decode_only_wall_time_s": 8.0 / scale,
            },
            "memory": {
                "cuda_max_allocated_bytes": 100.0 / scale,
                "cuda_max_reserved_bytes": 120.0 / scale,
            },
        },
        "requests": [
            {
                "request_id": index,
                "completion_token_ids": completion,
            }
            for index, completion in enumerate(tokens or [[1], [2]])
        ],
    }


class BackendMatrixConfigTest(unittest.TestCase):
    def test_profiles_form_two_by_two_matrix(self):
        axes = {
            (
                profile["decode_attention_backend"],
                profile["quant_gemm_backend"],
            )
            for profile in MATRIX_PROFILES.values()
        }

        self.assertEqual(
            axes,
            {
                ("flash", "triton"),
                ("flash", "cutlass"),
                ("cutlass", "triton"),
                ("cutlass", "cutlass"),
            },
        )
        self.assertEqual(len(AXIS_COMPARISONS), 5)
        for profile in MATRIX_PROFILES.values():
            self.assertEqual(profile["kv_cache_write_backend"], "cutlass")
            self.assertEqual(profile["rms_norm_backend"], "cutlass")
            self.assertEqual(profile["qk_norm_rope_backend"], "cutlass")

    def test_rotates_profile_order_between_repeats(self):
        first = rotated_profile_order(0)
        second = rotated_profile_order(1)

        self.assertEqual(set(first), set(MATRIX_PROFILES))
        self.assertEqual(second, first[1:] + first[:1])

    def test_validation_requires_model_length_to_cover_workload(self):
        args = argparse.Namespace(
            num_seqs=4,
            input_len=128,
            output_len=16,
            repeats=3,
            max_model_len=128,
            max_num_batched_tokens=512,
            gpu_memory_utilization=0.5,
        )

        with self.assertRaisesRegex(ValueError, "cover"):
            validate_args(args)


class BackendMatrixAggregationTest(unittest.TestCase):
    def make_runs(self, scales):
        return [
            {
                "repeat_index": index,
                "order_index": 0,
                "result": make_result(scale),
            }
            for index, scale in enumerate(scales)
        ]

    def test_uses_repeat_medians_for_axis_speedups(self):
        profile_runs = {
            "flash_triton": self.make_runs([0.9, 1.0, 1.1]),
            "flash_cutlass": self.make_runs([1.8, 2.0, 2.2]),
            "cutlass_triton": self.make_runs([2.7, 3.0, 3.3]),
            "cutlass_cutlass": self.make_runs([3.6, 4.0, 4.4]),
        }

        summaries = aggregate_profile_runs(profile_runs)
        comparisons = compare_profile_summaries(summaries)

        self.assertEqual(
            summaries["flash_triton"]["metrics"][
                "output_tokens_per_s"
            ]["median"],
            10.0,
        )
        self.assertAlmostEqual(
            comparisons["dense_w4a16_with_flash_attention"][
                "speedups"
            ]["output_tokens_per_s"],
            2.0,
        )
        self.assertAlmostEqual(
            comparisons["decode_attention_with_triton_gemm"][
                "speedups"
            ]["ttft_p50_s"],
            3.0,
        )
        self.assertAlmostEqual(
            comparisons["all_cutlass_vs_reference"]["speedups"][
                "tpot_p50_s"
            ],
            4.0,
        )

    def test_reports_paired_speedup_distribution(self):
        profile_runs = {
            "flash_triton": self.make_runs([1.0, 1.0, 1.0]),
            "flash_cutlass": self.make_runs([2.0, 2.0, 2.0]),
            "cutlass_triton": self.make_runs([3.0, 3.0, 3.0]),
            "cutlass_cutlass": self.make_runs([4.0, 4.0, 4.0]),
        }

        actual = paired_axis_speedups(profile_runs)

        metric = actual["dense_w4a16_with_flash_attention"][
            "metrics"
        ]["output_tokens_per_s"]
        self.assertEqual(metric["values_by_repeat"], [2.0, 2.0, 2.0])
        self.assertEqual(metric["median"], 2.0)
        self.assertEqual(metric["range_over_median"], 0.0)

    def test_reports_token_agreement_per_repeat(self):
        profile_runs = {
            name: [
                {
                    "repeat_index": 0,
                    "order_index": 0,
                    "result": make_result(
                        1.0,
                        tokens=(
                            [[1], [9]]
                            if name == "flash_cutlass"
                            else [[1], [2]]
                        ),
                    ),
                }
            ]
            for name in MATRIX_PROFILES
        }

        actual = compare_completion_tokens(profile_runs)

        self.assertEqual(
            actual["flash_cutlass"]["matching_request_count"],
            1,
        )
        self.assertEqual(
            actual["flash_cutlass"]["exact_equal_repeat_count"],
            0,
        )
        self.assertEqual(
            actual["cutlass_cutlass"]["exact_equal_repeat_count"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
