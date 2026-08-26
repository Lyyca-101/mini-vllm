#!/usr/bin/env python
"""Benchmark the Qwen3-MoE decode-attention x dense-W4A16 matrix."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_qwen3_moe_model_backends import (
    DEFAULT_MODEL,
    _benchmark_command,
)


MATRIX_PROFILES = {
    "flash_triton": {
        "decode_attention_backend": "flash",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
        "quant_gemm_backend": "triton",
    },
    "flash_cutlass": {
        "decode_attention_backend": "flash",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
        "quant_gemm_backend": "cutlass",
    },
    "cutlass_triton": {
        "decode_attention_backend": "cutlass",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
        "quant_gemm_backend": "triton",
    },
    "cutlass_cutlass": {
        "decode_attention_backend": "cutlass",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
        "quant_gemm_backend": "cutlass",
    },
}

REFERENCE_PROFILE = "flash_triton"
AXIS_COMPARISONS = {
    "decode_attention_with_triton_gemm": (
        "flash_triton",
        "cutlass_triton",
    ),
    "decode_attention_with_cutlass_gemm": (
        "flash_cutlass",
        "cutlass_cutlass",
    ),
    "dense_w4a16_with_flash_attention": (
        "flash_triton",
        "flash_cutlass",
    ),
    "dense_w4a16_with_cutlass_attention": (
        "cutlass_triton",
        "cutlass_cutlass",
    ),
    "all_cutlass_vs_reference": (
        "flash_triton",
        "cutlass_cutlass",
    ),
}

METRICS = {
    "output_tokens_per_s": {
        "path": ("metrics", "throughput", "output_tokens_per_s"),
        "higher_is_better": True,
    },
    "total_tokens_per_s": {
        "path": ("metrics", "throughput", "total_tokens_per_s"),
        "higher_is_better": True,
    },
    "ttft_p50_s": {
        "path": ("metrics", "ttft", "ttft_p50_s"),
        "higher_is_better": False,
    },
    "tpot_p50_s": {
        "path": ("metrics", "tpot", "tpot_p50_s"),
        "higher_is_better": False,
    },
    "decode_step_time_p50_s": {
        "path": (
            "metrics",
            "phase_stats",
            "decode_step_time_p50_s",
        ),
        "higher_is_better": False,
    },
    "prefill_only_wall_time_s": {
        "path": (
            "metrics",
            "phase_stats",
            "prefill_only_wall_time_s",
        ),
        "higher_is_better": False,
    },
    "decode_only_wall_time_s": {
        "path": (
            "metrics",
            "phase_stats",
            "decode_only_wall_time_s",
        ),
        "higher_is_better": False,
    },
    "cuda_max_allocated_bytes": {
        "path": ("metrics", "memory", "cuda_max_allocated_bytes"),
        "higher_is_better": False,
    },
    "cuda_max_reserved_bytes": {
        "path": ("metrics", "memory", "cuda_max_reserved_bytes"),
        "higher_is_better": False,
    },
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run the four decode-attention x dense-W4A16 backend profiles "
            "in isolated mini-vLLM processes and aggregate repetitions."
        )
    )
    parser.add_argument("model_dir", type=Path, nargs="?", default=DEFAULT_MODEL)
    parser.add_argument("--num-seqs", type=int, default=4)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.num_seqs <= 0 or args.input_len <= 0:
        raise ValueError("--num-seqs and --input-len must be positive")
    if args.output_len <= 1:
        raise ValueError("--output-len must be greater than 1 for TPOT")
    if args.repeats <= 0:
        raise ValueError("--repeats must be positive")
    if args.max_model_len < args.input_len + args.output_len:
        raise ValueError(
            "--max-model-len must cover input-len plus output-len"
        )
    if args.max_num_batched_tokens < args.max_model_len:
        raise ValueError(
            "--max-num-batched-tokens must be >= --max-model-len"
        )
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("--gpu-memory-utilization must be in (0, 1]")


def rotated_profile_order(repeat_index: int) -> list[str]:
    names = list(MATRIX_PROFILES)
    offset = repeat_index % len(names)
    return names[offset:] + names[:offset]


def metric_value(result: dict[str, Any], path: tuple[str, ...]) -> float:
    value: Any = result
    for key in path:
        value = value[key]
    if value is None:
        raise ValueError(f"metric {'.'.join(path)} is null")
    return float(value)


def summarize_distribution(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot summarize an empty metric distribution")
    median = statistics.median(values)
    return {
        "median": median,
        "min": min(values),
        "max": max(values),
        "range_over_median": (
            (max(values) - min(values)) / median
            if median != 0
            else 0.0
        ),
    }


def completion_tokens(result: dict[str, Any]) -> list[list[int]]:
    requests = sorted(result["requests"], key=lambda item: item["request_id"])
    return [request["completion_token_ids"] for request in requests]


def aggregate_profile_runs(
    profile_runs: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    summaries = {}
    for profile_name, runs in profile_runs.items():
        summaries[profile_name] = {
            "run_count": len(runs),
            "metrics": {
                metric_name: summarize_distribution(
                    [
                        metric_value(run["result"], spec["path"])
                        for run in runs
                    ]
                )
                for metric_name, spec in METRICS.items()
            },
        }
    return summaries


def speedup(
    baseline_value: float,
    candidate_value: float,
    *,
    higher_is_better: bool,
) -> float:
    if baseline_value <= 0 or candidate_value <= 0:
        raise ValueError("speedup metrics must be positive")
    if higher_is_better:
        return candidate_value / baseline_value
    return baseline_value / candidate_value


def compare_profile_summaries(
    profile_summaries: dict[str, Any],
) -> dict[str, Any]:
    comparisons = {}
    for comparison_name, (baseline_name, candidate_name) in (
        AXIS_COMPARISONS.items()
    ):
        comparisons[comparison_name] = {
            "baseline_profile": baseline_name,
            "candidate_profile": candidate_name,
            "speedup_gt_1_favors": candidate_name,
            "speedups": {
                metric_name: speedup(
                    profile_summaries[baseline_name]["metrics"][
                        metric_name
                    ]["median"],
                    profile_summaries[candidate_name]["metrics"][
                        metric_name
                    ]["median"],
                    higher_is_better=spec["higher_is_better"],
                )
                for metric_name, spec in METRICS.items()
            },
        }
    return comparisons


def paired_axis_speedups(
    profile_runs: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    runs_by_repeat = {
        profile_name: {
            run["repeat_index"]: run["result"] for run in runs
        }
        for profile_name, runs in profile_runs.items()
    }
    comparisons = {}
    for comparison_name, (baseline_name, candidate_name) in (
        AXIS_COMPARISONS.items()
    ):
        repeat_indices = sorted(runs_by_repeat[baseline_name])
        if repeat_indices != sorted(runs_by_repeat[candidate_name]):
            raise ValueError(
                f"paired repeats differ for {comparison_name}"
            )
        metric_distributions = {}
        for metric_name, spec in METRICS.items():
            values = [
                speedup(
                    metric_value(
                        runs_by_repeat[baseline_name][repeat_index],
                        spec["path"],
                    ),
                    metric_value(
                        runs_by_repeat[candidate_name][repeat_index],
                        spec["path"],
                    ),
                    higher_is_better=spec["higher_is_better"],
                )
                for repeat_index in repeat_indices
            ]
            metric_distributions[metric_name] = {
                "values_by_repeat": values,
                **summarize_distribution(values),
            }
        comparisons[comparison_name] = {
            "baseline_profile": baseline_name,
            "candidate_profile": candidate_name,
            "speedup_gt_1_favors": candidate_name,
            "metrics": metric_distributions,
        }
    return comparisons


def compare_completion_tokens(
    profile_runs: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    reference_by_repeat = {
        run["repeat_index"]: completion_tokens(run["result"])
        for run in profile_runs[REFERENCE_PROFILE]
    }
    comparisons = {}
    for profile_name, runs in profile_runs.items():
        equal_repeats = 0
        matching_requests = 0
        request_count = 0
        for run in runs:
            reference = reference_by_repeat[run["repeat_index"]]
            candidate = completion_tokens(run["result"])
            equal_repeats += int(reference == candidate)
            matching_requests += sum(
                expected == actual
                for expected, actual in zip(reference, candidate)
            )
            request_count += len(reference)
        comparisons[profile_name] = {
            "exact_equal_repeat_count": equal_repeats,
            "repeat_count": len(runs),
            "matching_request_count": matching_requests,
            "request_count": request_count,
        }
    return comparisons


def run_profile(
    args: argparse.Namespace,
    profile_name: str,
    repeat_index: int,
    order_index: int,
    json_out: Path,
) -> dict[str, Any]:
    print(
        f"running repeat {repeat_index + 1}/{args.repeats}, "
        f"profile {profile_name}",
        flush=True,
    )
    completed = subprocess.run(
        _benchmark_command(
            args,
            MATRIX_PROFILES[profile_name],
            json_out,
        ),
        cwd=ROOT,
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        if completed.stderr:
            print(completed.stderr, file=sys.stderr)
        raise RuntimeError(
            f"profile {profile_name} repeat {repeat_index} failed "
            f"with exit code {completed.returncode}"
        )
    result = json.loads(json_out.read_text(encoding="utf-8"))
    return {
        "repeat_index": repeat_index,
        "order_index": order_index,
        "result": result,
    }


def git_commit() -> str:
    completed = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return (
        completed.stdout.strip()
        if completed.returncode == 0
        else "unknown"
    )


def main(argv=None):
    args = parse_args(argv)
    try:
        validate_args(args)
        if not args.model_dir.is_dir():
            raise ValueError(f"model directory not found: {args.model_dir}")
        if args.raw_dir is not None:
            args.raw_dir.mkdir(parents=True, exist_ok=True)
            raw_context = None
            raw_root = args.raw_dir
        else:
            raw_context = tempfile.TemporaryDirectory(
                prefix="qwen3-moe-backend-matrix-"
            )
            raw_root = Path(raw_context.name)

        try:
            profile_runs = {name: [] for name in MATRIX_PROFILES}
            execution_order = []
            for repeat_index in range(args.repeats):
                order = rotated_profile_order(repeat_index)
                execution_order.append(order)
                for order_index, profile_name in enumerate(order):
                    run = run_profile(
                        args,
                        profile_name,
                        repeat_index,
                        order_index,
                        raw_root
                        / f"repeat_{repeat_index}_{profile_name}.json",
                    )
                    profile_runs[profile_name].append(run)
        finally:
            if raw_context is not None:
                raw_context.cleanup()

        profile_summaries = aggregate_profile_runs(profile_runs)
        comparisons = compare_profile_summaries(profile_summaries)
        paired_comparisons = paired_axis_speedups(profile_runs)
        token_agreement = compare_completion_tokens(profile_runs)
    except (
        json.JSONDecodeError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    payload = {
        "schema_version": 1,
        "benchmark": "qwen3_moe_backend_2x2_pilot",
        "model_dir": str(args.model_dir),
        "git_commit": git_commit(),
        "workload": {
            "num_seqs": args.num_seqs,
            "input_len": args.input_len,
            "output_len": args.output_len,
            "repeats": args.repeats,
            "max_model_len": args.max_model_len,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "temperature": args.temperature,
            "seed": args.seed,
        },
        "profiles": MATRIX_PROFILES,
        "execution_order": execution_order,
        "metric_definition": {
            "speedup_gt_1_favors": "candidate profile",
            "throughput": "candidate / baseline",
            "latency_and_memory": "baseline / candidate",
            "summary": "median, min, max, and range/median over repeats",
        },
        "profile_summaries": profile_summaries,
        "axis_comparisons": comparisons,
        "paired_axis_comparisons": paired_comparisons,
        "completion_token_agreement": token_agreement,
        "raw_runs": profile_runs,
        "benchmark_complete": True,
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    print(serialized)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
