import unittest
from unittest.mock import Mock, patch

import torch

from nanovllm.engine.model_runner import ModelRunner
from scripts.diagnose_qwen3_moe_backend_logits import (
    AXIS_COMPARISONS,
    PROFILES,
    REFERENCE_PROFILE,
    compare_profile_logits,
)


class ModelRunnerLogitsTest(unittest.TestCase):
    def make_runner(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner.rank = 0
        runner.world_size = 1
        runner._prepare_run = Mock(
            return_value=(
                torch.tensor([1]),
                torch.tensor([0]),
                True,
            )
        )
        runner.run_model = Mock(
            return_value=torch.tensor(
                [[1.0, 2.0]],
                dtype=torch.float16,
            )
        )
        return runner

    @patch("nanovllm.engine.model_runner.reset_context")
    def test_run_with_logits_returns_cpu_fp32_and_resets_context(
        self,
        reset_context,
    ):
        runner = self.make_runner()

        actual = runner.run_with_logits([object()], [])

        self.assertEqual(actual.device.type, "cpu")
        self.assertEqual(actual.dtype, torch.float32)
        runner._prepare_run.assert_called_once()
        runner.run_model.assert_called_once()
        reset_context.assert_called_once_with()

    @patch("nanovllm.engine.model_runner.reset_context")
    def test_regular_run_still_samples_logits(self, reset_context):
        runner = self.make_runner()
        runner.prepare_sample = Mock(return_value=torch.tensor([1.0]))
        runner.sampler = Mock(return_value=torch.tensor([7]))

        actual = runner.run([object()], [])

        self.assertEqual(actual, [7])
        runner.prepare_sample.assert_called_once()
        runner.sampler.assert_called_once()
        reset_context.assert_called_once_with()

    def test_run_with_logits_rejects_tensor_parallel_execution(self):
        runner = self.make_runner()
        runner.world_size = 2

        with self.assertRaisesRegex(RuntimeError, "requires TP=1"):
            runner.run_with_logits([object()], [])


class LogitsComparisonTest(unittest.TestCase):
    def test_profiles_form_two_by_two_isolation_matrix(self):
        self.assertEqual(REFERENCE_PROFILE, "flash_triton")
        self.assertEqual(
            {
                (
                    profile["decode_attention_backend"],
                    profile["quant_gemm_backend"],
                )
                for profile in PROFILES.values()
            },
            {
                ("flash", "triton"),
                ("flash", "cutlass"),
                ("cutlass", "triton"),
                ("cutlass", "cutlass"),
            },
        )
        for profile in PROFILES.values():
            self.assertEqual(profile["kv_cache_write_backend"], "cutlass")
            self.assertEqual(profile["rms_norm_backend"], "cutlass")
            self.assertEqual(profile["qk_norm_rope_backend"], "cutlass")

        self.assertEqual(len(AXIS_COMPARISONS), 4)
        for reference_name, candidate_name in AXIS_COMPARISONS.values():
            changed_axes = {
                key
                for key in (
                    "decode_attention_backend",
                    "quant_gemm_backend",
                )
                if PROFILES[reference_name][key]
                != PROFILES[candidate_name][key]
            }
            self.assertEqual(len(changed_axes), 1)

    def make_step(self, logits):
        return {
            "step_index": 0,
            "phase": "prefill",
            "workload_indices": [0, 1],
            "selected_tokens": [2, 0],
            "logits": torch.tensor(logits, dtype=torch.float32),
        }

    def test_reports_top1_flip_and_error_metrics(self):
        reference = [
            self.make_step(
                [
                    [1.0, 2.0, 3.0],
                    [5.0, 4.0, 0.0],
                ]
            )
        ]
        candidate = [
            self.make_step(
                [
                    [1.0, 4.0, 3.0],
                    [5.1, 4.0, 0.0],
                ]
            )
        ]

        actual = compare_profile_logits(
            reference,
            candidate,
            top_k=2,
        )

        self.assertEqual(actual["comparison_count"], 2)
        self.assertEqual(actual["top1_match_count"], 1)
        self.assertEqual(actual["top1_match_rate"], 0.5)
        self.assertFalse(actual["all_top1_equal"])
        self.assertAlmostEqual(actual["max_abs_error"], 2.0)
        self.assertEqual(
            actual["first_top1_mismatch"]["workload_index"],
            0,
        )
        mismatch = actual["comparisons"][0]
        self.assertEqual(mismatch["reference_top1"], 2)
        self.assertEqual(mismatch["candidate_top1"], 1)
        self.assertEqual(mismatch["candidate_forced_token_rank"], 2)

    def test_rejects_different_workload_order(self):
        reference = [self.make_step([[1, 2, 3], [3, 2, 1]])]
        candidate_step = self.make_step([[1, 2, 3], [3, 2, 1]])
        candidate_step["workload_indices"] = [1, 0]

        with self.assertRaisesRegex(ValueError, "workload order"):
            compare_profile_logits(
                reference,
                [candidate_step],
                top_k=2,
            )


if __name__ == "__main__":
    unittest.main()
