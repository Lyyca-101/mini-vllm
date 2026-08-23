import unittest

import torch

from scripts.diagnose_qwen3_w4a16_projections import (
    PROJECTIONS,
    comparison_metrics,
    parse_args,
    projection_prefix,
    selected_projections,
    summarize,
    validate_args,
)


class ProjectionManifestTest(unittest.TestCase):
    def test_projection_prefixes_separate_attention_and_experts(self):
        self.assertEqual(
            projection_prefix(PROJECTIONS["q_proj"], 3, 7),
            "model.layers.3.self_attn.q_proj",
        )
        self.assertEqual(
            projection_prefix(PROJECTIONS["expert_down"], 3, 7),
            "model.layers.3.mlp.experts.7.down_proj",
        )

    def test_all_selects_each_projection_once(self):
        selected = selected_projections(["all"])

        self.assertEqual(
            [case.name for case in selected],
            list(PROJECTIONS),
        )

    def test_rejects_all_combined_with_explicit_projection(self):
        args = parse_args(["--projection", "all", "q_proj"])

        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            validate_args(args)

    def test_rejects_non_positive_m(self):
        args = parse_args(["--m", "0"])

        with self.assertRaisesRegex(ValueError, "must be positive"):
            validate_args(args)


class ProjectionMetricTest(unittest.TestCase):
    def test_comparison_reports_top1_flip_and_error(self):
        expected = torch.tensor(
            [[1.0, 3.0, 2.0], [5.0, 4.0, 0.0]]
        )
        actual = torch.tensor(
            [[1.0, 2.0, 4.0], [5.0, 4.0, 0.0]]
        )

        metrics = comparison_metrics(
            expected,
            actual,
            rtol=0.0,
            atol=0.0,
        )

        self.assertFalse(metrics["allclose"])
        self.assertEqual(metrics["max_abs_error"], 2.0)
        self.assertEqual(metrics["row_argmax_match_count"], 1)
        self.assertEqual(metrics["row_count"], 2)
        self.assertEqual(metrics["row_argmax_match_rate"], 0.5)
        self.assertAlmostEqual(
            metrics["exact_element_match_fraction"],
            4 / 6,
        )

    def test_summary_lists_contract_failure_and_pairwise_argmax(self):
        def result(name, passed, max_error, relative_l2, matches):
            return {
                "case_name": name,
                "shape": {"M": 1, "K": 128, "N": 128},
                "cutlass_contract_passed": passed,
                "comparisons_fp32_output": {
                    "cutlass_vs_triton": {
                        "max_abs_error": max_error,
                        "relative_l2_error": relative_l2,
                        "row_count": 2,
                        "row_argmax_match_count": matches,
                    }
                },
            }

        actual = summarize(
            [
                result("q_proj", True, 0.1, 0.01, 2),
                result("o_proj", False, 0.3, 0.02, 1),
            ]
        )

        self.assertEqual(actual["case_count"], 2)
        self.assertFalse(actual["cutlass_contract_all_passed"])
        self.assertEqual(actual["cutlass_contract_failure_count"], 1)
        self.assertEqual(
            actual["cutlass_contract_failures"][0]["case_name"],
            "o_proj",
        )
        self.assertEqual(
            actual["cutlass_vs_triton_worst_max_abs_error"],
            0.3,
        )
        self.assertEqual(
            actual["cutlass_vs_triton_row_argmax_mismatch_count"],
            1,
        )
        self.assertEqual(actual["cutlass_vs_triton_row_count"], 4)


if __name__ == "__main__":
    unittest.main()
