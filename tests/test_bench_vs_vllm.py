import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from bench_vs_vllm import (
    SIDES,
    CaseSpec,
    aggregate_side,
    build_prompt_ids,
    build_run_plan,
    build_side_command,
    build_workload,
    compare_sides,
    metric_value,
    parse_case_spec,
    run_paths,
    token_agreement,
    validate_payload,
)


class FakeTokenizer:

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [11, 12, 13]


class TestCaseSpec(unittest.TestCase):

    def test_default_case_string_parses(self):
        cases = parse_case_spec("1:128:64,4:128:64,16:512:64,4:2048:64")
        self.assertEqual(
            [(c.batch, c.prompt_len, c.output_len) for c in cases],
            [(1, 128, 64), (4, 128, 64), (16, 512, 64), (4, 2048, 64)],
        )

    def test_duplicates_are_dropped(self):
        cases = parse_case_spec("4:128:64,4:128:64")
        self.assertEqual(len(cases), 1)

    def test_bad_case_specs_are_rejected(self):
        for bad in ("4:128", "4:128:64:9", "a:128:64", "0:128:64", "4:0:64",
                    "4:128:1", "  "):
            with self.assertRaises(ValueError):
                parse_case_spec(bad)

    def test_derived_limits(self):
        case = CaseSpec(batch=4, prompt_len=2048, output_len=64)
        self.assertEqual(case.max_model_len, 2048 + 64 + 64)
        self.assertEqual(case.max_num_batched_tokens, 4 * 2048)
        small = CaseSpec(batch=1, prompt_len=128, output_len=64)
        self.assertEqual(small.max_num_batched_tokens, 512)


class TestWorkload(unittest.TestCase):

    def test_prompt_ids_repeat_and_truncate(self):
        ids = build_prompt_ids("ignored", FakeTokenizer(), 7)
        self.assertEqual(ids, [11, 12, 13, 11, 12, 13, 11])

    def test_workload_cycles_texts_per_request(self):
        case = CaseSpec(batch=3, prompt_len=4, output_len=8)
        workload = build_workload(
            case, ("first text", "second text"), FakeTokenizer()
        )
        self.assertEqual(workload["case_id"], "b3_p4_o8")
        self.assertEqual(len(workload["prompts_token_ids"]), 3)
        # The tokenizer is fake and returns the same tokens for every text,
        # so only the length contract can be checked here.
        for prompt in workload["prompts_token_ids"]:
            self.assertEqual(len(prompt), 4)
        self.assertEqual(workload["output_len"], 8)
        self.assertEqual(workload["max_model_len"], 4 + 8 + 64)


class TestRunPlan(unittest.TestCase):

    def test_plan_alternates_side_order(self):
        cases = parse_case_spec("1:128:64,4:128:64")
        plan = build_run_plan(cases, 2)
        self.assertEqual(len(plan), 2 * 2 * 2)
        self.assertEqual(
            [spec.order_index for spec in plan], list(range(len(plan)))
        )
        first_round = [spec.side for spec in plan[:2]]
        second_case = [spec.side for spec in plan[2:4]]
        second_round = [spec.side for spec in plan[4:6]]
        self.assertEqual(first_round, ["minivllm", "vllm"])
        self.assertEqual(second_case, ["vllm", "minivllm"])
        self.assertEqual(second_round, ["vllm", "minivllm"])

    def test_repeats_must_be_positive(self):
        with self.assertRaises(ValueError):
            build_run_plan([CaseSpec(1, 8, 4)], 0)

    def test_run_paths_are_per_case_and_side(self):
        cases = parse_case_spec("4:128:64")
        spec = build_run_plan(cases, 1)[0]
        workload_path, out_path = run_paths(Path("/raw"), spec)
        self.assertEqual(
            workload_path, Path("/raw/b4_p128_o64/workload.json")
        )
        self.assertEqual(out_path.name, "minivllm_r0.json")


class TestSideCommand(unittest.TestCase):

    def test_command_includes_common_and_side_flags(self):
        args = SimpleNamespace(
            model="/opt/models/Qwen3-30B-A3B-GPTQ-Int4",
            seed=20260920,
            temperature=1e-5,
            gpu_memory_utilization=0.5,
            enforce_eager=False,
            warmup=True,
            quantization="gptq_marlin",
        )
        command = build_side_command(
            "/mini/python",
            Path("/repo/scripts/run_ab_side.py"),
            Path("/raw/b4_p128_o64/workload.json"),
            Path("/raw/b4_p128_o64/vllm_r0.json"),
            args,
            "vllm",
        )
        self.assertIn("--side", command)
        self.assertEqual(command[command.index("--side") + 1], "vllm")
        self.assertIn("--quantization", command)
        self.assertEqual(
            command[command.index("--quantization") + 1], "gptq_marlin"
        )
        self.assertNotIn("--enforce-eager", command)
        mini_command = build_side_command(
            "/mini/python",
            Path("/repo/scripts/run_ab_side.py"),
            Path("/raw/b4_p128_o64/workload.json"),
            Path("/raw/b4_p128_o64/minivllm_r0.json"),
            args,
            "minivllm",
        )
        self.assertNotIn("--quantization", mini_command)
        args.enforce_eager = True
        args.warmup = False
        eager_command = build_side_command(
            "/mini/python",
            Path("/repo/scripts/run_ab_side.py"),
            Path("/raw/w.json"),
            Path("/raw/o.json"),
            args,
            "minivllm",
        )
        self.assertIn("--enforce-eager", eager_command)
        self.assertIn("--no-warmup", eager_command)


def make_workload(batch=2, output_len=4):
    return {
        "case_id": "b2_p8_o4",
        "batch": batch,
        "output_len": output_len,
        "max_model_len": 128,
        "max_num_batched_tokens": 512,
        "prompts_token_ids": [[1, 2, 3] for _ in range(batch)],
    }


def make_payload(side="minivllm", batch=2, output_len=4, **overrides):
    payload = {
        "case_id": "b2_p8_o4",
        "engine": {"side": side, "load_s": 10.0},
        "latency": {"ttft_p50_s": 0.5, "ttft_p90_s": 0.9, "tpot_p50_s": 0.2},
        "totals": {"output_tokens_per_s": 5.0},
        "memory": {"torch_max_allocated_bytes": 1024},
        "requests": [
            {"index": i, "output_token_ids": list(range(output_len))}
            for i in range(batch)
        ],
    }
    for key, value in overrides.items():
        section = key.split(".", 1)[0]
        payload[section][key.split(".", 1)[1]] = value
    return payload


class TestValidation(unittest.TestCase):

    def test_valid_payload_passes(self):
        validate_payload(make_workload(), make_payload(), "minivllm")
        validate_payload(
            make_workload(), make_payload(side="vllm"), "vllm"
        )

    def test_wrong_side_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "runner"):
            validate_payload(
                make_workload(), make_payload(side="vllm"), "minivllm"
            )

    def test_wrong_token_count_is_rejected(self):
        payload = make_payload()
        payload["requests"][0]["output_token_ids"] = [1]
        with self.assertRaisesRegex(ValueError, "expected 4"):
            validate_payload(make_workload(), payload, "minivllm")

    def test_missing_requests_are_rejected(self):
        payload = make_payload()
        payload["requests"] = payload["requests"][:1]
        with self.assertRaisesRegex(ValueError, "expected 2 requests"):
            validate_payload(make_workload(), payload, "minivllm")

    def test_case_id_mismatch_is_rejected(self):
        payload = make_payload()
        payload["case_id"] = "other"
        with self.assertRaisesRegex(ValueError, "case_id"):
            validate_payload(make_workload(), payload, "minivllm")


class TestAggregation(unittest.TestCase):

    def test_metric_value_reads_each_section(self):
        payload = make_payload()
        self.assertEqual(metric_value(payload, "load_s"), 10.0)
        self.assertEqual(metric_value(payload, "ttft_p50_s"), 0.5)
        self.assertEqual(metric_value(payload, "output_tokens_per_s"), 5.0)
        self.assertEqual(
            metric_value(payload, "torch_max_allocated_bytes"), 1024
        )

    def make_run(self, repeat_index, values):
        return {
            "repeat_index": repeat_index,
            "ok": True,
            "payload": make_payload(**values),
        }

    def test_aggregate_takes_median_across_repeats(self):
        runs = [
            self.make_run(0, {"engine.load_s": 10.0}),
            self.make_run(1, {"engine.load_s": 30.0}),
            self.make_run(2, {"engine.load_s": 20.0}),
        ]
        summary = aggregate_side(runs, 3)
        self.assertEqual(summary["ok_runs"], 3)
        self.assertEqual(summary["metrics"]["load_s"]["median"], 20.0)
        self.assertEqual(
            summary["metrics"]["load_s"]["values_by_repeat"], [10.0, 30.0, 20.0]
        )

    def test_aggregate_skips_failed_runs(self):
        runs = [
            self.make_run(0, {"engine.load_s": 10.0}),
            {"repeat_index": 1, "ok": False},
        ]
        summary = aggregate_side(runs, 2)
        self.assertEqual(summary["failed_runs"], 1)
        self.assertEqual(summary["metrics"]["load_s"]["median"], 10.0)

    def test_compare_sides_direction(self):
        mini = aggregate_side(
            [self.make_run(0, {
                "engine.load_s": 20.0,
                "latency.ttft_p50_s": 0.05,
                "totals.output_tokens_per_s": 100.0,
            })],
            1,
        )
        vllm = aggregate_side(
            [self.make_run(0, {
                "engine.load_s": 10.0,
                "latency.ttft_p50_s": 0.10,
                "totals.output_tokens_per_s": 50.0,
            })],
            1,
        )
        comparison = compare_sides(mini, vllm)
        ratios = comparison["ratios"]
        # mini is 2x slower to load and to first token, but 2x faster in
        # decode throughput.
        self.assertEqual(ratios["load_s"], 2.0)
        self.assertEqual(ratios["ttft_p50_s"], 0.5)
        self.assertEqual(ratios["output_tokens_per_s"], 2.0)
        self.assertIn("load_s", comparison["lower_is_better"])
        self.assertNotIn(
            "output_tokens_per_s", comparison["lower_is_better"]
        )


class TestTokenAgreement(unittest.TestCase):

    def test_agreement_counts_exact_matches(self):
        mini_payload = make_payload()
        mini_payload["requests"][1]["output_token_ids"] = [9, 9, 9, 9]
        vllm_payload = make_payload()
        mini_runs = [{
            "repeat_index": 0,
            "ok": True,
            "payload": mini_payload,
        }]
        vllm_runs = [{
            "repeat_index": 0,
            "ok": True,
            "payload": vllm_payload,
        }]
        agreement = token_agreement(mini_runs, vllm_runs)
        self.assertEqual(agreement["request_count"], 2)
        self.assertEqual(agreement["matching_request_count"], 1)
        self.assertEqual(agreement["per_repeat"][0]["matching_request_count"], 1)

    def test_agreement_pairs_only_shared_repeats(self):
        mini_runs = [
            {"repeat_index": 0, "ok": True, "payload": make_payload()},
            {"repeat_index": 1, "ok": True, "payload": make_payload()},
        ]
        vllm_runs = [
            {"repeat_index": 1, "ok": True, "payload": make_payload()},
        ]
        agreement = token_agreement(mini_runs, vllm_runs)
        self.assertEqual(agreement["repeat_count"], 1)
        self.assertEqual(agreement["request_count"], 2)
        self.assertEqual(agreement["matching_request_count"], 2)


class TestCliHelp(unittest.TestCase):

    def test_help_exits_zero(self):
        result = subprocess.run(
            [sys.executable, "bench_vs_vllm.py", "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("--vllm-python", result.stdout)

    def test_dry_run_lists_plan_without_gpu(self):
        result = subprocess.run(
            [
                sys.executable,
                "bench_vs_vllm.py",
                "--cases", "1:128:8",
                "--repeats", "1",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("2 runs = 1 cases x 2 sides x 1 repeats", result.stdout)
        self.assertIn("b1_p128_o8/minivllm_r0", result.stdout)
        self.assertIn("b1_p128_o8/vllm_r0", result.stdout)


if __name__ == "__main__":
    unittest.main()
