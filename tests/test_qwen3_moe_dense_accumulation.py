import unittest
from unittest.mock import Mock

import torch

from scripts.diagnose_qwen3_moe_dense_accumulation import (
    build_input_ids,
    compare_routes,
    compare_teacher_forced_nll,
    compare_tensors,
    evaluate_correctness_gate,
    parse_args,
    summarize,
    validate_args,
)


class DenseAccumulationConfigTest(unittest.TestCase):
    def test_synthetic_input_reproduces_requested_length_and_continuation(self):
        args = parse_args(
            [
                "--input-len",
                "8",
                "--num-seqs",
                "4",
                "--workload-index",
                "3",
                "--continuation",
                "220",
            ]
        )
        tokenizer = Mock(all_special_ids=[0, 1])
        spec = Mock(vocab_size=1024)

        token_ids, source = build_input_ids(args, tokenizer, spec)

        self.assertEqual(source, "synthetic_workload")
        self.assertEqual(len(token_ids), 9)
        self.assertEqual(token_ids[-1], 220)

    def test_semantic_prompt_uses_chat_template(self):
        args = parse_args(
            ["--prompt", "Why can tiny errors accumulate?", "--continuation"]
        )
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [10, 11, 12]
        spec = Mock(vocab_size=1024)

        token_ids, source = build_input_ids(args, tokenizer, spec)

        self.assertEqual(source, "semantic_prompt")
        self.assertEqual(token_ids, [10, 11, 12])
        tokenizer.apply_chat_template.assert_called_once()

    def test_semantic_prompt_accepts_batch_encoding_mapping(self):
        args = parse_args(["--prompt", "Map this prompt.", "--continuation"])
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = {
            "input_ids": [10, 11, 12],
            "attention_mask": [1, 1, 1],
        }
        spec = Mock(vocab_size=1024)

        token_ids, source = build_input_ids(args, tokenizer, spec)

        self.assertEqual(source, "semantic_prompt")
        self.assertEqual(token_ids, [10, 11, 12])

    def test_accepts_auto_candidate_backend(self):
        args = parse_args(["--candidate-backend", "auto"])

        self.assertEqual(args.candidate_backend, "auto")

    def test_rejects_out_of_range_workload_index(self):
        args = parse_args(["--num-seqs", "2", "--workload-index", "2"])

        with self.assertRaisesRegex(ValueError, "workload-index"):
            validate_args(args)

    def test_rejects_invalid_correctness_gate_threshold(self):
        args = parse_args(["--min-local-route-set-overlap", "1.01"])

        with self.assertRaisesRegex(ValueError, "must be in"):
            validate_args(args)


class DenseAccumulationMetricTest(unittest.TestCase):
    def test_compare_routes_reports_boundary_flip(self):
        reference = Mock(
            expert_ids=torch.tensor([[0, 1]]),
            router_weights=torch.tensor([[0.6, 0.4]]),
            router_logits=torch.tensor([[3.0, 2.01, 2.0]]),
        )
        candidate = Mock(
            expert_ids=torch.tensor([[0, 2]]),
            router_weights=torch.tensor([[0.6, 0.4]]),
            router_logits=torch.tensor([[3.0, 2.0, 2.01]]),
        )

        actual = compare_routes(reference, candidate)

        self.assertFalse(actual["all_equal"])
        self.assertFalse(actual["selected_sets_all_equal"])
        self.assertEqual(actual["token_mismatch_count"], 1)
        self.assertEqual(actual["selected_expert_overlap_count"], 1)
        self.assertEqual(actual["selected_expert_count"], 2)
        self.assertEqual(actual["selected_expert_overlap_rate"], 0.5)
        self.assertEqual(
            actual["minimum_token_selected_expert_overlap_rate"],
            0.5,
        )
        self.assertEqual(
            actual["first_mismatch"]["token_index"],
            0,
        )
        self.assertAlmostEqual(
            actual["first_mismatch"]["reference_boundary_margin"],
            0.01,
            places=6,
        )

    def test_teacher_forced_nll_compares_shared_targets(self):
        reference_logits = torch.tensor(
            [
                [3.0, 1.0, 0.0],
                [0.0, 3.0, 1.0],
                [1.0, 0.0, 3.0],
            ]
        )
        candidate_logits = reference_logits.clone()
        candidate_logits[0, 1] += 0.5
        input_ids = torch.tensor([0, 1, 2])

        actual = compare_teacher_forced_nll(
            reference_logits,
            candidate_logits,
            input_ids,
        )

        self.assertEqual(actual["target_token_count"], 2)
        self.assertGreater(
            actual["candidate_over_reference_perplexity"],
            0.0,
        )
        self.assertGreater(actual["mean_abs_token_nll_delta"], 0.0)

    def test_teacher_forced_nll_rejects_single_token(self):
        with self.assertRaisesRegex(ValueError, "at least two tokens"):
            compare_teacher_forced_nll(
                torch.zeros((1, 4)),
                torch.zeros((1, 4)),
                torch.tensor([1]),
            )

    def test_compare_tensors_reports_row_argmax_flip(self):
        expected = torch.tensor([[1.0, 3.0, 2.0]])
        actual = torch.tensor([[1.0, 2.0, 4.0]])

        metrics = compare_tensors(
            expected,
            actual,
            rtol=0.0,
            atol=0.0,
        )

        self.assertFalse(metrics["allclose"])
        self.assertEqual(metrics["max_abs_error"], 2.0)
        self.assertEqual(metrics["row_argmax_match_count"], 0)
        self.assertEqual(metrics["row_argmax_match_rate"], 0.0)

    def test_summary_finds_first_propagated_router_mismatch(self):
        def metric(allclose, max_error):
            return {
                "allclose": allclose,
                "max_abs_error": max_error,
            }

        layers = [
            {
                "layer_index": 0,
                "local_same_input": {
                    "stages": {"block.output": metric(True, 0.01)},
                    "routes": {
                        "all_equal": True,
                        "token_mismatch_count": 0,
                    },
                },
                "propagated": {
                    "block_output": metric(True, 0.01),
                    "routes": {
                        "all_equal": True,
                        "token_mismatch_count": 0,
                    },
                },
            },
            {
                "layer_index": 1,
                "local_same_input": {
                    "stages": {"block.output": metric(True, 0.02)},
                    "routes": {
                        "all_equal": True,
                        "token_mismatch_count": 0,
                    },
                },
                "propagated": {
                    "block_output": metric(False, 0.3),
                    "routes": {
                        "all_equal": False,
                        "token_mismatch_count": 1,
                    },
                },
            },
        ]

        actual = summarize(layers, {"top1_equal": False})

        self.assertIsNone(actual["first_local_router_mismatch_layer"])
        self.assertEqual(
            actual["first_propagated_router_mismatch_layer"],
            1,
        )
        self.assertEqual(
            actual["first_propagated_block_not_allclose_layer"],
            1,
        )
        self.assertEqual(
            actual["worst_propagated_block_max_abs_error"],
            0.3,
        )
        self.assertTrue(actual["semantic_divergence_detected"])

    def test_correctness_gate_does_not_require_exact_top1(self):
        layers = [
            {
                "local_same_input": {
                    "routes": {
                        "selected_expert_count": 16,
                        "selected_expert_overlap_count": 15,
                    },
                    "stages": {
                        "block.output": {
                            "all_finite": True,
                            "relative_l2_error": 0.004,
                        }
                    },
                }
            }
        ]
        final_logits = {
            "last_position": {
                "all_finite": True,
                "relative_l2_error": 0.07,
            },
            "top1_equal": False,
        }

        actual = evaluate_correctness_gate(
            layers,
            final_logits,
            min_local_route_set_overlap=0.9,
            max_local_block_relative_l2_error=0.005,
            max_final_logits_relative_l2_error=0.08,
        )

        self.assertTrue(actual["passed"])
        self.assertFalse(actual["exact_top1_equal_diagnostic"])

    def test_correctness_gate_reports_each_failed_criterion(self):
        layers = [
            {
                "local_same_input": {
                    "routes": {
                        "selected_expert_count": 8,
                        "selected_expert_overlap_count": 6,
                    },
                    "stages": {
                        "block.output": {
                            "all_finite": True,
                            "relative_l2_error": 0.02,
                        }
                    },
                }
            }
        ]
        final_logits = {
            "last_position": {
                "all_finite": True,
                "relative_l2_error": 0.1,
            },
            "top1_equal": True,
        }

        actual = evaluate_correctness_gate(
            layers,
            final_logits,
            min_local_route_set_overlap=0.9,
            max_local_block_relative_l2_error=0.005,
            max_final_logits_relative_l2_error=0.08,
        )

        self.assertFalse(actual["passed"])
        self.assertFalse(
            actual["criteria"]["local_route_set_overlap"]["passed"]
        )
        self.assertFalse(
            actual["criteria"][
                "worst_local_block_relative_l2_error"
            ]["passed"]
        )
        self.assertFalse(
            actual["criteria"]["final_logits_relative_l2_error"][
                "passed"
            ]
        )


if __name__ == "__main__":
    unittest.main()
