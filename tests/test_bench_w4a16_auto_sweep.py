import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bench_w4a16_auto_sweep import (
    CommonArgs,
    DEFAULT_PROFILES,
    RunSpec,
    SweepCase,
    build_bench_command,
    build_cases,
    build_run_plan,
    compare_profiles,
    completion_token_agreement,
    evaluate_case_gates,
    evaluate_class_gates,
    extract_metrics,
    parse_int_list,
    profile_position_counts,
    rotated_profiles,
    summarize_metric,
    validate_payload,
)


def make_common() -> CommonArgs:
    return CommonArgs(
        model="/opt/models/Qwen3-30B-A3B-GPTQ-Int4",
        seed=20260920,
        temperature=1e-5,
        gpu_memory_utilization=0.5,
        decode_attention_backend="flash",
        kv_cache_write_backend="cutlass",
        rms_norm_backend="cutlass",
        qk_norm_rope_backend="cutlass",
    )


def make_payload(
    case: SweepCase,
    profile: str,
    completion_ids_by_workload_index=None,
) -> dict:
    batch = case.batch
    requests = []
    for index in range(batch):
        requests.append({
            "request_id": index,
            "workload_index": index,
            "finish_reason": "length",
            "completion_token_ids": (
                None if completion_ids_by_workload_index is None
                else completion_ids_by_workload_index[index]
            ),
        })
    return {
        "config": {
            "decode_attention_backend_effective": "flash",
            "kv_cache_write_backend_effective": "cutlass",
            "rms_norm_backend_effective": "cutlass",
            "qk_norm_rope_backend_effective": "cutlass",
            "quant_gemm_backend_effective": profile,
            "enforce_eager": True,
        },
        "workload": {
            "request_count": batch,
            "input_tokens_total": batch * case.input_len,
            "output_tokens_total": batch * case.output_len,
        },
        "requests": requests,
        "metrics": {
            "ttft": {"ttft_p50_s": 0.5, "ttft_p90_s": 0.9},
            "tpot": {"tpot_p50_s": 0.2, "tpot_p90_s": 0.3},
            "throughput": {
                "output_tokens_per_s": 10.0,
                "total_tokens_per_s": 20.0,
            },
            "phase_stats": {
                "single_step_time_p50_s": 0.19,
                "single_step_time_p90_s": 0.25,
                "extend_only_wall_time_s": 0.4,
                "single_only_wall_time_s": 3.0,
            },
            "execution": {
                "graph_replay_decode_tokens": 0,
                "model_forward_count": 5,
            },
            "scheduler": {"total_steps": 5},
            "memory": {
                "cuda_max_allocated_bytes": 1024,
                "cuda_max_reserved_bytes": 2048,
            },
        },
    }


class TestCaseMatrix(unittest.TestCase):

    def test_default_matrix_matches_handoff(self):
        cases = build_cases((1, 4, 16), (128, 512), 16, True)
        self.assertEqual(
            [(case.batch, case.input_len, case.output_len) for case in cases],
            [
                (1, 128, 16), (1, 512, 16),
                (4, 128, 16), (4, 512, 16),
                (16, 128, 16), (16, 512, 16),
                (1, 2048, 64), (4, 2048, 64),
            ],
        )

    def test_extended_duplicates_are_dropped(self):
        cases = build_cases((1,), (2048,), 64, True, extended_cases=((1, 2048, 64),))
        self.assertEqual(len(cases), 1)

    def test_output_len_must_support_tpot(self):
        with self.assertRaisesRegex(ValueError, "output_len"):
            build_cases((1,), (128,), 1, False)

    def test_parse_int_list_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            parse_int_list("1,,x", "batches")
        with self.assertRaises(ValueError):
            parse_int_list("0,1", "batches")
        with self.assertRaises(ValueError):
            parse_int_list("  ", "batches")
        self.assertEqual(parse_int_list("1, 4, 16", "batches"), (1, 4, 16))

    def test_derived_case_limits(self):
        case = SweepCase(batch=4, input_len=512, output_len=16)
        self.assertEqual(case.max_model_len, 512 + 16 + 64)
        self.assertEqual(case.max_num_batched_tokens, 4 * 512)
        self.assertEqual(case.engine_max_num_seqs, 4)
        self.assertEqual(case.case_id, "b4_p512_o16")

    def test_expected_auto_routing_uses_grouped_dense(self):
        # The V7 grouped-kernel dense entry wins the whole M curve for the
        # attention projections, so auto routes every phase to it regardless
        # of the old AUTO_CUTLASS_MIN_M thresholds.
        prefill_large = SweepCase(4, 128, 16)
        self.assertEqual(
            prefill_large.expected_auto_routing(),
            {
                "prefill": {"q_proj": "grouped", "kv_proj": "grouped", "o_proj": "grouped"},
                "decode": {"q_proj": "grouped", "kv_proj": "grouped", "o_proj": "grouped"},
            },
        )
        # Small prefill and single-request decode route the same way.
        mixed = SweepCase(1, 128, 16)
        self.assertEqual(
            mixed.expected_auto_routing()["prefill"],
            {"q_proj": "grouped", "kv_proj": "grouped", "o_proj": "grouped"},
        )


class TestRotationAndPlan(unittest.TestCase):

    def test_rotation_matches_archived_execution_order(self):
        self.assertEqual(
            [rotated_profiles(DEFAULT_PROFILES, offset) for offset in range(3)],
            [
                ("triton", "cutlass", "auto"),
                ("cutlass", "auto", "triton"),
                ("auto", "triton", "cutlass"),
            ],
        )

    def test_rotation_is_latin_square_per_case(self):
        cases = build_cases((1, 4, 16), (128, 512), 16, True)
        plan = build_run_plan(cases, DEFAULT_PROFILES, 3)
        for case in cases:
            positions = profile_position_counts(plan, case.case_id)
            self.assertEqual(
                positions,
                {
                    "triton": {0: 1, 1: 1, 2: 1},
                    "cutlass": {0: 1, 1: 1, 2: 1},
                    "auto": {0: 1, 1: 1, 2: 1},
                },
            )

    def test_plan_shape_and_order_indices(self):
        cases = build_cases((1, 4), (128,), 16, False)
        plan = build_run_plan(cases, DEFAULT_PROFILES, 3)
        self.assertEqual(len(plan), 2 * 3 * 3)
        self.assertEqual(
            [spec.order_index for spec in plan],
            list(range(len(plan))),
        )
        for spec in plan:
            self.assertEqual(spec.case, cases[spec.case_index])
            self.assertEqual(
                spec.profile,
                rotated_profiles(DEFAULT_PROFILES, spec.repeat_index + spec.case_index)[
                    spec.profile_position
                ],
            )

    def test_repeats_must_be_positive(self):
        with self.assertRaises(ValueError):
            build_run_plan([SweepCase(1, 128, 16)], DEFAULT_PROFILES, 0)


class TestBenchCommand(unittest.TestCase):

    def test_command_flags_follow_handoff_recipe(self):
        case = SweepCase(batch=4, input_len=128, output_len=16)
        spec = RunSpec(
            order_index=0,
            repeat_index=0,
            case_index=0,
            case=case,
            profile="auto",
            profile_position=2,
        )
        json_path = Path("/tmp/raw/b4_p128_o16/auto_r0.json")
        command = build_bench_command(make_common(), spec, json_path, interpreter="PY")
        expected = [
            "PY", "-B", "bench.py",
            "--model", "/opt/models/Qwen3-30B-A3B-GPTQ-Int4",
            "--num-seqs", "4",
            "--input-len", "128",
            "--output-len", "16",
            "--seed", "20260920",
            "--temperature", "1e-05",
            "--max-model-len", "208",
            "--max-num-batched-tokens", "512",
            "--engine-max-num-seqs", "4",
            "--gpu-memory-utilization", "0.5",
            "--prompt-source", "random",
            "--decode-attention-backend", "flash",
            "--kv-cache-write-backend", "cutlass",
            "--rms-norm-backend", "cutlass",
            "--qk-norm-rope-backend", "cutlass",
            "--quant-gemm-backend", "auto",
            "--enforce-eager",
            "--warmup",
            "--sync-step-timing",
            "--json-out", "/tmp/raw/b4_p128_o16/auto_r0.json",
        ]
        self.assertEqual(command, expected)


class TestMetricsAndValidation(unittest.TestCase):

    def test_extract_metrics_maps_bench_fields(self):
        metrics = extract_metrics(make_payload(SweepCase(4, 128, 16), "auto"))
        self.assertEqual(metrics["ttft_p50_s"], 0.5)
        self.assertEqual(metrics["prefill_only_wall_time_s"], 0.4)
        self.assertEqual(metrics["decode_only_wall_time_s"], 3.0)
        self.assertEqual(metrics["decode_step_time_p50_s"], 0.19)
        self.assertEqual(metrics["output_tokens_per_s"], 10.0)
        self.assertEqual(metrics["cuda_max_allocated_bytes"], 1024)

    def test_validate_payload_accepts_consistent_payload(self):
        spec = RunSpec(0, 0, 0, SweepCase(4, 128, 16), "auto", 2)
        validate_payload(spec, make_common(), make_payload(spec.case, "auto"))

    def test_validate_payload_rejects_wrong_effective_backend(self):
        spec = RunSpec(0, 0, 0, SweepCase(4, 128, 16), "auto", 2)
        payload = make_payload(spec.case, "triton")
        with self.assertRaisesRegex(ValueError, "quant_gemm_backend_effective"):
            validate_payload(spec, make_common(), payload)

    def test_validate_payload_rejects_wrong_token_totals(self):
        spec = RunSpec(0, 0, 0, SweepCase(4, 128, 16), "auto", 2)
        payload = make_payload(spec.case, "auto")
        payload["workload"]["input_tokens_total"] = 511
        with self.assertRaisesRegex(ValueError, "input_tokens_total"):
            validate_payload(spec, make_common(), payload)

    def test_validate_payload_rejects_non_length_finish(self):
        spec = RunSpec(0, 0, 0, SweepCase(4, 128, 16), "auto", 2)
        payload = make_payload(spec.case, "auto")
        payload["requests"][0]["finish_reason"] = "eos"
        with self.assertRaisesRegex(ValueError, "finished with"):
            validate_payload(spec, make_common(), payload)

    def test_validate_payload_rejects_graph_replay_under_eager(self):
        spec = RunSpec(0, 0, 0, SweepCase(4, 128, 16), "auto", 2)
        payload = make_payload(spec.case, "auto")
        payload["metrics"]["execution"]["graph_replay_decode_tokens"] = 4
        with self.assertRaisesRegex(ValueError, "graph replay"):
            validate_payload(spec, make_common(), payload)

    def test_validate_payload_rejects_forward_step_mismatch(self):
        spec = RunSpec(0, 0, 0, SweepCase(4, 128, 16), "auto", 2)
        payload = make_payload(spec.case, "auto")
        payload["metrics"]["execution"]["model_forward_count"] = 6
        with self.assertRaisesRegex(ValueError, "model_forward_count"):
            validate_payload(spec, make_common(), payload)


class TestAggregation(unittest.TestCase):

    def test_summarize_metric_handles_none_and_spread(self):
        summary = summarize_metric([1.0, None, 2.0, 3.0])
        self.assertEqual(summary["median"], 2.0)
        self.assertEqual(summary["min"], 1.0)
        self.assertEqual(summary["max"], 3.0)
        self.assertAlmostEqual(summary["range_over_median"], 1.0)
        self.assertEqual(summary["values_by_repeat"], [1.0, None, 2.0, 3.0])
        self.assertIsNone(summarize_metric([None, None]))

    def make_run(self, repeat_index: int, profile: str, metrics: dict):
        return {
            "repeat_index": repeat_index,
            "profile": profile,
            "ok": True,
            "metrics": metrics,
        }

    def test_compare_profiles_direction_and_pairing(self):
        baseline = [
            self.make_run(0, "triton", {"ttft_p50_s": 2.0, "output_tokens_per_s": 10.0}),
            self.make_run(1, "triton", {"ttft_p50_s": 4.0, "output_tokens_per_s": 10.0}),
        ]
        candidate = [
            self.make_run(0, "auto", {"ttft_p50_s": 1.0, "output_tokens_per_s": 20.0}),
            # Repeat 1 missing for the candidate: pairing drops it.
            self.make_run(2, "auto", {"ttft_p50_s": 1.0, "output_tokens_per_s": 20.0}),
        ]
        comparison = compare_profiles(baseline, candidate, "triton", "auto")
        self.assertEqual(comparison["shared_repeat_count"], 1)
        # Latency speedup is baseline/candidate = 2.0; throughput is
        # candidate/baseline = 2.0. Both directions read ">1 = candidate wins".
        self.assertEqual(comparison["median_speedups"]["ttft_p50_s"], 2.0)
        self.assertEqual(comparison["median_speedups"]["output_tokens_per_s"], 2.0)
        self.assertEqual(
            comparison["candidate_over_baseline_median"]["ttft_p50_s"], 0.5
        )
        paired = comparison["paired_speedups"]["ttft_p50_s"]
        # values_by_repeat aligns with repeat indices 0..max; repeat 2 has a
        # candidate but no baseline, so it stays unpaired (None).
        self.assertEqual(
            paired["values_by_repeat"], [0.5, None, None]
        )

    def test_compare_profiles_skips_zero_and_missing_values(self):
        baseline = [
            self.make_run(0, "triton", {"tpot_p90_s": 0.0, "ttft_p50_s": 2.0}),
        ]
        candidate = [
            self.make_run(0, "auto", {"tpot_p90_s": 1.0, "ttft_p50_s": 2.0}),
        ]
        comparison = compare_profiles(baseline, candidate, "triton", "auto")
        self.assertIsNone(comparison["median_speedups"]["tpot_p90_s"])
        self.assertEqual(comparison["median_speedups"]["ttft_p50_s"], 1.0)

    def test_completion_token_agreement_counts_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            def write_payload(name: str, ids_by_index: dict) -> str:
                path = Path(tmp) / name
                payload = make_payload(SweepCase(2, 128, 16), "auto", ids_by_index)
                path.write_text(json.dumps(payload), encoding="utf-8")
                return str(path)

            baseline_runs = [
                {"repeat_index": 0, "ok": True, "raw_path": write_payload(
                    "triton_r0.json", {0: [1, 2, 3], 1: [4, 5, 6]}
                )},
                {"repeat_index": 1, "ok": True, "raw_path": write_payload(
                    "triton_r1.json", {0: [1, 2, 3], 1: [4, 5, 6]}
                )},
            ]
            candidate_runs = [
                {"repeat_index": 0, "ok": True, "raw_path": write_payload(
                    "auto_r0.json", {0: [1, 2, 3], 1: [4, 9, 6]}
                )},
                {"repeat_index": 1, "ok": True, "raw_path": write_payload(
                    "auto_r1.json", {0: [1, 2, 3], 1: [4, 5, 6]}
                )},
            ]
            agreement = completion_token_agreement(baseline_runs, candidate_runs)
            self.assertEqual(agreement["repeat_count"], 2)
            self.assertEqual(agreement["request_count"], 4)
            self.assertEqual(agreement["matching_request_count"], 3)
            self.assertEqual(agreement["exact_equal_repeat_count"], 1)
            self.assertEqual(
                [entry["matching_request_count"] for entry in agreement["per_repeat"]],
                [1, 2],
            )


class TestGates(unittest.TestCase):

    def summaries_with_medians(self, medians_by_profile: dict[str, dict]):
        summaries = {}
        for profile, medians in medians_by_profile.items():
            summaries[profile] = {
                "metrics": {
                    name: {"median": value}
                    for name, value in medians.items()
                }
            }
        return summaries

    def test_gates_pass_within_threshold(self):
        summaries = self.summaries_with_medians({
            "triton": {"ttft_p50_s": 0.600, "ttft_p90_s": 1.0, "tpot_p50_s": 0.180, "output_tokens_per_s": 19.0},
            "cutlass": {"ttft_p50_s": 0.400, "ttft_p90_s": 0.9, "tpot_p50_s": 0.220, "output_tokens_per_s": 17.0},
            "auto": {"ttft_p50_s": 0.420, "ttft_p90_s": 0.95, "tpot_p50_s": 0.189, "output_tokens_per_s": 19.1},
        })
        gates = evaluate_case_gates(summaries, DEFAULT_PROFILES)
        # auto TTFT is compared against the better prefill backend (cutlass).
        self.assertAlmostEqual(
            gates["gates"]["auto_ttft_p50_vs_best_prefill_backend"]["ratio"],
            0.420 / 0.400,
        )
        # The p90 informational gate regresses past 5% here, but it must not
        # affect the case verdict.
        self.assertEqual(
            gates["gates"]["informational_auto_ttft_p90_vs_best_prefill_backend"]["status"],
            "fail",
        )
        self.assertEqual(gates["status"], "pass")

    def test_latency_gate_boundary_is_inclusive(self):
        summaries = self.summaries_with_medians({
            "triton": {"ttft_p50_s": 0.400, "tpot_p50_s": 0.200, "output_tokens_per_s": 10.0},
            "cutlass": {"ttft_p50_s": 0.400, "tpot_p50_s": 0.200, "output_tokens_per_s": 10.0},
            "auto": {"ttft_p50_s": 0.420, "tpot_p50_s": 0.200, "output_tokens_per_s": 10.0},
        })
        gates = evaluate_case_gates(summaries, DEFAULT_PROFILES)
        self.assertAlmostEqual(
            gates["gates"]["auto_ttft_p50_vs_best_prefill_backend"]["ratio"], 1.05
        )
        self.assertEqual(
            gates["gates"]["auto_ttft_p50_vs_best_prefill_backend"]["status"], "pass"
        )

    def test_latency_gate_fails_above_threshold(self):
        summaries = self.summaries_with_medians({
            "triton": {"ttft_p50_s": 0.400, "tpot_p50_s": 0.200, "output_tokens_per_s": 10.0},
            "cutlass": {"ttft_p50_s": 0.400, "tpot_p50_s": 0.200, "output_tokens_per_s": 10.0},
            "auto": {"ttft_p50_s": 0.4201, "tpot_p50_s": 0.200, "output_tokens_per_s": 10.0},
        })
        gates = evaluate_case_gates(summaries, DEFAULT_PROFILES)
        self.assertEqual(gates["status"], "fail")

    def test_tpot_gate_fails_on_triton_regression(self):
        summaries = self.summaries_with_medians({
            "triton": {"ttft_p50_s": 0.400, "tpot_p50_s": 0.200, "output_tokens_per_s": 10.0},
            "cutlass": {"ttft_p50_s": 0.400, "tpot_p50_s": 0.200, "output_tokens_per_s": 10.0},
            "auto": {"ttft_p50_s": 0.400, "tpot_p50_s": 0.211, "output_tokens_per_s": 10.0},
        })
        gates = evaluate_case_gates(summaries, DEFAULT_PROFILES)
        self.assertEqual(
            gates["gates"]["auto_tpot_p50_vs_triton"]["status"], "fail"
        )

    def test_missing_profile_makes_gate_not_evaluable(self):
        summaries = self.summaries_with_medians({
            "triton": {"ttft_p50_s": 0.400, "tpot_p50_s": 0.200, "output_tokens_per_s": 10.0},
        })
        gates = evaluate_case_gates(summaries, DEFAULT_PROFILES)
        self.assertEqual(gates["status"], "not_evaluable")

    def test_class_gates_aggregate_and_fail(self):
        case_gates = {}
        for case_id, ratio in {
            "b1_p128_o16": 0.99,
            "b4_p128_o16": 0.97,
            "b16_p128_o16": 0.98,
        }.items():
            case_gates[case_id] = {
                "gates": {
                    "auto_output_throughput_vs_triton": {"ratio": ratio}
                }
            }
        result = evaluate_class_gates(case_gates)
        self.assertEqual(result["status"], "pass")
        self.assertAlmostEqual(
            result["classes"]["by_prompt_len"]["p128"][
                "median_auto_over_triton_output_tokens_per_s"
            ],
            0.98,
        )
        case_gates["b1_p512_o16"] = {
            "gates": {"auto_output_throughput_vs_triton": {"ratio": 0.90}}
        }
        result = evaluate_class_gates(case_gates)
        self.assertEqual(result["status"], "fail")

    def test_class_gates_not_evaluable_when_empty(self):
        self.assertEqual(evaluate_class_gates({})["status"], "not_evaluable")


class TestCliHelp(unittest.TestCase):

    def test_help_exits_zero(self):
        result = subprocess.run(
            [sys.executable, "bench_w4a16_auto_sweep.py", "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("--profiles", result.stdout)
        self.assertIn("--dry-run", result.stdout)


if __name__ == "__main__":
    unittest.main()
