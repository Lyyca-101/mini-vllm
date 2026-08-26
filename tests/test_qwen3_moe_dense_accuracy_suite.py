import argparse
import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_qwen3_moe_dense_accuracy import (
    aggregate_cases,
    diagnostic_command,
    evaluate_suite_gate,
    load_manifest,
    select_cases,
)


class SemanticAccuracyManifestTest(unittest.TestCase):
    def write_manifest(self, payload):
        directory = tempfile.TemporaryDirectory()
        path = Path(directory.name) / "manifest.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return directory, path

    def test_loads_and_selects_fixed_cases(self):
        directory, path = self.write_manifest(
            {
                "schema_version": 1,
                "cases": [
                    {"case_name": "a", "prompt": "alpha"},
                    {"case_name": "b", "prompt": "beta"},
                ],
            }
        )
        self.addCleanup(directory.cleanup)

        manifest = load_manifest(path)
        selected = select_cases(manifest, ["b"])

        self.assertEqual([case["case_name"] for case in selected], ["b"])

    def test_rejects_duplicate_case_names(self):
        directory, path = self.write_manifest(
            {
                "schema_version": 1,
                "cases": [
                    {"case_name": "same", "prompt": "alpha"},
                    {"case_name": "same", "prompt": "beta"},
                ],
            }
        )
        self.addCleanup(directory.cleanup)

        with self.assertRaisesRegex(ValueError, "unique"):
            load_manifest(path)


class SemanticAccuracyAggregationTest(unittest.TestCase):
    def make_case(
        self,
        *,
        passed,
        tokens,
        reference_nll,
        candidate_nll,
        route_overlap,
        local_error,
        logit_error,
        top1_equal,
    ):
        return {
            "passed": passed,
            "final_top1_equal": top1_equal,
            "correctness_gate": {
                "criteria": {
                    "all_finite": {
                        "observed": True,
                    },
                    "local_route_set_overlap": {
                        "observed": route_overlap,
                    },
                    "worst_local_block_relative_l2_error": {
                        "observed": local_error,
                    },
                    "final_logits_relative_l2_error": {
                        "observed": logit_error,
                    },
                }
            },
            "teacher_forced": {
                "target_token_count": tokens,
                "reference_mean_nll": reference_nll,
                "candidate_mean_nll": candidate_nll,
                "candidate_over_reference_perplexity": math.exp(
                    candidate_nll - reference_nll
                ),
                "mean_abs_token_nll_delta": 0.1,
                "max_abs_token_nll_delta": 0.3,
            },
        }

    def test_aggregates_weighted_nll_and_gate_failures(self):
        cases = [
            self.make_case(
                passed=True,
                tokens=1,
                reference_nll=2.0,
                candidate_nll=2.1,
                route_overlap=1.0,
                local_error=0.002,
                logit_error=0.04,
                top1_equal=True,
            ),
            self.make_case(
                passed=False,
                tokens=3,
                reference_nll=4.0,
                candidate_nll=4.2,
                route_overlap=0.998,
                local_error=0.004,
                logit_error=0.09,
                top1_equal=False,
            ),
        ]

        actual = aggregate_cases(cases)

        self.assertEqual(actual["case_count"], 2)
        self.assertEqual(actual["passed_case_count"], 1)
        self.assertFalse(actual["all_cases_passed"])
        self.assertEqual(actual["final_top1_match_count"], 1)
        self.assertAlmostEqual(actual["reference_mean_nll"], 3.5)
        self.assertAlmostEqual(actual["candidate_mean_nll"], 3.675)
        self.assertEqual(actual["minimum_local_route_set_overlap"], 0.998)
        self.assertEqual(
            actual["worst_final_logits_relative_l2_error"],
            0.09,
        )

    def test_suite_gate_uses_nll_not_legacy_pointwise_logit_gate(self):
        cases = [
            self.make_case(
                passed=False,
                tokens=10,
                reference_nll=4.0,
                candidate_nll=4.005,
                route_overlap=0.9995,
                local_error=0.004,
                logit_error=0.09,
                top1_equal=True,
            )
        ]
        aggregate = aggregate_cases(cases)

        actual = evaluate_suite_gate(
            cases,
            aggregate,
            min_local_route_set_overlap=0.999,
            max_local_block_relative_l2_error=0.005,
            max_aggregate_nll_delta=0.01,
            max_case_perplexity_ratio=1.05,
        )

        self.assertTrue(actual["passed"])
        self.assertEqual(
            actual["legacy_pointwise_gate_passed_count"],
            0,
        )
        self.assertEqual(actual["final_top1_match_count_diagnostic"], 1)

    def test_command_terminates_empty_continuation_before_options(self):
        args = argparse.Namespace(
            model_dir=Path("/model"),
            device_index=0,
            seed=7,
            rtol=0.02,
            atol=0.02,
            top_k=5,
            candidate_backend="auto",
            min_local_route_set_overlap=0.999,
            max_local_block_relative_l2_error=0.005,
            max_final_logits_relative_l2_error=0.08,
        )

        command = diagnostic_command(
            args,
            {"case_name": "case", "prompt": "hello"},
            Path("/tmp/result.json"),
        )

        continuation_index = command.index("--continuation")
        self.assertEqual(
            command[continuation_index + 1],
            "--candidate-backend",
        )
        candidate_index = command.index("--candidate-backend")
        self.assertEqual(command[candidate_index + 1], "auto")


if __name__ == "__main__":
    unittest.main()
