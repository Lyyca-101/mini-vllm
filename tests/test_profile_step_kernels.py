import unittest

from scripts.profile_step_kernels import aggregate_kernel_times, categorize_kernel


class CategorizeKernelTest(unittest.TestCase):
    def test_dense_and_moe_grouped_are_split_by_template_flag(self):
        self.assertEqual(
            categorize_kernel(
                "void (anonymous namespace)::grouped_w4a16_kernel<true, "
                "false, false, 2048, 512, 16>(cutlass::half_t const*)"
            ),
            "dense_grouped_w4a16",
        )
        self.assertEqual(
            categorize_kernel(
                "void (anonymous namespace)::grouped_w4a16_kernel<false, "
                "false, false, 2048, 768, 16>(cutlass::half_t const*)"
            ),
            "moe_grouped_w4a16",
        )

    def test_known_prefixes_map_to_their_categories(self):
        self.assertEqual(
            categorize_kernel("(anonymous namespace)::moe_swiglu_kernel(float const*)"),
            "moe_swiglu",
        )
        self.assertEqual(
            categorize_kernel("void flash::flash_fwd_splitkv_kernel<...>"),
            "attention",
        )
        self.assertEqual(
            categorize_kernel(
                "void flash::flash_fwd_splitkv_combine_kernel<...>"
            ),
            "attention",
        )
        self.assertEqual(
            categorize_kernel("(anonymous namespace)::moe_combine_kernel(...)"),
            "moe_combine",
        )
        self.assertEqual(
            categorize_kernel("(anonymous namespace)::rms_norm_kernel<true, 2048>"),
            "rms_norm",
        )
        self.assertEqual(
            categorize_kernel("Memcpy DtoH (Device -> Pageable)"),
            "memcpy",
        )

    def test_unknown_names_fall_back_to_other(self):
        self.assertEqual(categorize_kernel("weird_kernel_v9"), "other")


class AggregateKernelTimesTest(unittest.TestCase):
    def test_per_step_division_and_category_rollup(self):
        result = aggregate_kernel_times(
            {
                "grouped_w4a16_kernel<true, ...>": (96, 9600.0),
                "rms_norm_kernel<true, 2048>": (48, 240.0),
                "weird_kernel_v9": (4, 100.0),
            },
            step_count=2,
        )
        self.assertEqual(result["step_count"], 2)
        self.assertAlmostEqual(result["total_kernel_us_per_step"], 4970.0)
        by_category = {
            row["category"]: row for row in result["categories"]
        }
        self.assertAlmostEqual(
            by_category["dense_grouped_w4a16"]["us_per_step"], 4800.0
        )
        self.assertAlmostEqual(
            by_category["dense_grouped_w4a16"]["count_per_step"], 48.0
        )
        self.assertAlmostEqual(
            by_category["other"]["pct_of_total"], 50.0 / 4970.0
        )
        self.assertEqual(
            result["kernels"][0]["name"], "grouped_w4a16_kernel<true, ...>"
        )

    def test_zero_step_count_is_rejected(self):
        with self.assertRaises(ValueError):
            aggregate_kernel_times({}, step_count=0)


if __name__ == "__main__":
    unittest.main()
