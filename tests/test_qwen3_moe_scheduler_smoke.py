import unittest

from scripts.run_qwen3_moe_scheduler_smoke import (
    PREFIX_BLOCK_TOKENS,
    _build_prefix_prompts,
    _finalize_records,
    _execution_shape,
)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        self.assert_no_special_tokens = not add_special_tokens
        if text.startswith("共同背景"):
            return [1, 2, 3]
        if "问题一" in text:
            return [7]
        return [8, 9]

    def decode(self, token_ids):
        return ",".join(map(str, token_ids))


class Qwen3MoeSchedulerSmokeTest(unittest.TestCase):
    def test_prefix_workload_shares_exactly_one_full_block(self):
        first, second = _build_prefix_prompts(FakeTokenizer())

        self.assertEqual(
            first[:PREFIX_BLOCK_TOKENS],
            second[:PREFIX_BLOCK_TOKENS],
        )
        self.assertEqual(len(first), PREFIX_BLOCK_TOKENS + 1)
        self.assertEqual(len(second), PREFIX_BLOCK_TOKENS + 2)
        self.assertNotEqual(
            first[PREFIX_BLOCK_TOKENS:],
            second[PREFIX_BLOCK_TOKENS:],
        )

    def test_execution_shape_distinguishes_unified_groups(self):
        self.assertEqual(_execution_shape(1, 1), "heterogeneous")
        self.assertEqual(_execution_shape(1, 0), "extend")
        self.assertEqual(_execution_shape(0, 1), "single")

    def test_request_metrics_match_ttft_and_tpot_definitions(self):
        records = {
            3: {
                "request_id": 3,
                "case_name": "timing",
                "submit_time_s": 0.1,
                "prompt_tokens": 4,
                "first_token_time_s": 0.2,
                "finish_time_s": 0.4,
                "completion_token_ids": [5, 6, 7],
            }
        }

        actual = _finalize_records(FakeTokenizer(), records)[0]

        self.assertAlmostEqual(actual["ttft_ms"], 100.0)
        self.assertAlmostEqual(actual["latency_ms"], 300.0)
        self.assertAlmostEqual(actual["tpot_ms"], 100.0)
        self.assertEqual(actual["completion"], "5,6,7")


if __name__ == "__main__":
    unittest.main()
