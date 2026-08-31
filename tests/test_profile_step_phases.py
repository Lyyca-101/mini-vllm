import unittest
from collections import defaultdict

from scripts.profile_step_phases import percentile, summarize_phase_times


def make_times(**phases):
    return defaultdict(list, phases)


class StepPhaseProfileTest(unittest.TestCase):

    def test_percentile_handles_empty_and_small(self):
        self.assertIsNone(percentile([], 50))
        self.assertEqual(percentile([3.0], 90), 3.0)
        self.assertEqual(percentile([1.0, 2.0, 3.0], 50), 2.0)

    def test_summarize_reports_ms_and_counts(self):
        summary = summarize_phase_times({
            "single": make_times(
                step_wall=[0.07, 0.08],
                schedule=[0.001, 0.002],
            ),
        })
        single = summary["single"]
        self.assertEqual(single["step_count"], 2)
        self.assertAlmostEqual(single["step_wall"]["p50_ms"], 70.0)
        self.assertAlmostEqual(single["schedule"]["mean_ms"], 1.5)
        self.assertNotIn("commit", single)

    def test_summarize_skips_empty_shapes(self):
        summary = summarize_phase_times({
            "extend": make_times(),
        })
        self.assertEqual(summary["extend"]["step_count"], 0)


if __name__ == "__main__":
    unittest.main()
