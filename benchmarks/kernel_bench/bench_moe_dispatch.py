"""Microbenchmark Qwen3-MoE dispatch and route combine operations."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernels.moe.cutlass_moe_combine_loader import (
    _launch_cutlass_moe_combine,
    cutlass_moe_combine,
)
from kernels.moe.cutlass_moe_dispatch_loader import (
    _launch_cutlass_moe_dispatch,
    _launch_cutlass_moe_histogram,
    _launch_cutlass_moe_prefix,
    _launch_cutlass_moe_scatter,
    cutlass_moe_dispatch,
)
from kernels.moe.reference import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_HOT_EXPERTS,
    QWEN3_MOE_TOP_K,
    _moe_combine_reference_unchecked,
    _moe_dispatch_reference_unchecked,
    expert_token_histogram,
    generate_qwen3_moe_workload,
    moe_combine_reference,
    moe_dispatch_reference,
)

DTYPE_NAME = "float16"
ROUTING_DISTRIBUTIONS = ("uniform", "skewed")
PHASE_KERNEL_NAMES = {
    "dispatch": "pytorch_moe_dispatch_reference",
    "combine": "pytorch_moe_combine_reference",
    "cutlass_combine": "cutlass_moe_combine_v0",
    "cutlass_histogram": "cutlass_moe_dispatch_v0_histogram",
    "cutlass_prefix": "cutlass_moe_dispatch_v0_prefix",
    "cutlass_scatter": "cutlass_moe_dispatch_v0_scatter",
    "cutlass_dispatch": "cutlass_moe_dispatch_v0",
}

CUTLASS_DISPATCH_PHASES = {
    "cutlass_histogram",
    "cutlass_prefix",
    "cutlass_scatter",
    "cutlass_dispatch",
}

REQUIRED_RESULT_FIELDS = {
    "kernel_name",
    "case_name",
    "dtype",
    "shape",
    "warmup_iters",
    "bench_iters",
    "latency_avg_ms",
    "latency_p50_ms",
    "latency_p90_ms",
    "latency_p99_ms",
    "throughput_tokens_per_s",
    "bandwidth_gb_per_s",
    "tflops",
    "device_name",
    "torch_version",
    "cuda_version",
    "git_commit",
}


@dataclass(frozen=True)
class MoeCase:
    num_tokens: int
    routing_distribution: str

    @property
    def name(self) -> str:
        return f"t{self.num_tokens}_{self.routing_distribution}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Qwen3-MoE PyTorch and CuTe dispatch/combine."
        )
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[128, 512, 2048, 4096],
    )
    parser.add_argument(
        "--routing",
        nargs="+",
        choices=ROUTING_DISTRIBUTIONS,
        default=list(ROUTING_DISTRIBUTIONS),
    )
    parser.add_argument(
        "--phase",
        dest="phases",
        nargs="+",
        choices=tuple(PHASE_KERNEL_NAMES),
        default=list(PHASE_KERNEL_NAMES),
    )
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=100)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="Print the selected case manifest without requiring CUDA.",
    )
    return parser.parse_args(argv)


def validate_args(args):
    if any(tokens <= 0 for tokens in args.tokens):
        raise ValueError(f"all token counts must be positive, got {args.tokens}")
    if args.warmup_iters < 0:
        raise ValueError("--warmup-iters must be non-negative")
    if args.bench_iters <= 0:
        raise ValueError("--bench-iters must be positive")
    if args.device_index < 0:
        raise ValueError("--device-index must be non-negative")
    if not math.isfinite(args.atol) or args.atol < 0:
        raise ValueError("--atol must be finite and non-negative")
    if not math.isfinite(args.rtol) or args.rtol < 0:
        raise ValueError("--rtol must be finite and non-negative")


def selected_cases(args):
    return [
        MoeCase(tokens, routing)
        for tokens in args.tokens
        for routing in args.routing
    ]


def case_manifest(args):
    return [
        {
            "case_name": case.name,
            "num_tokens": case.num_tokens,
            "routing_distribution": case.routing_distribution,
            "hidden_size": QWEN3_MOE_HIDDEN_SIZE,
            "num_experts": QWEN3_MOE_EXPERTS,
            "top_k": QWEN3_MOE_TOP_K,
        }
        for case in selected_cases(args)
    ]


def percentile(values, quantile):
    if not values:
        raise ValueError("cannot calculate a percentile of an empty sequence")
    if not 0 <= quantile <= 1:
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")

    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(
        ordered[lower] * (1 - fraction) + ordered[upper] * fraction
    )


def build_result(
    *,
    phase,
    case,
    warmup_iters,
    bench_iters,
    latencies_ms,
    hot_expert_fraction,
    max_abs_error,
    mean_abs_error,
    device_name,
    torch_version,
    cuda_version,
    git_commit,
    git_dirty,
):
    latency_avg_ms = statistics.fmean(latencies_ms)
    is_combine = phase in ("combine", "cutlass_combine")
    combine_flops = (
        2.0
        * case.num_tokens
        * QWEN3_MOE_TOP_K
        * QWEN3_MOE_HIDDEN_SIZE
    )
    result = {
        "kernel_name": PHASE_KERNEL_NAMES[phase],
        "case_name": case.name,
        "dtype": DTYPE_NAME,
        "shape": {
            "T": case.num_tokens,
            "H": QWEN3_MOE_HIDDEN_SIZE,
            "E": QWEN3_MOE_EXPERTS,
            "top_k": QWEN3_MOE_TOP_K,
            "routing": case.routing_distribution,
        },
        "warmup_iters": warmup_iters,
        "bench_iters": bench_iters,
        "latency_avg_ms": latency_avg_ms,
        "latency_p50_ms": percentile(latencies_ms, 0.50),
        "latency_p90_ms": percentile(latencies_ms, 0.90),
        "latency_p99_ms": percentile(latencies_ms, 0.99),
        "throughput_tokens_per_s": (
            case.num_tokens * 1000.0 / latency_avg_ms
        ),
        "bandwidth_gb_per_s": None,
        "tflops": (
            combine_flops / (latency_avg_ms * 1e-3) / 1e12
            if is_combine
            else None
        ),
        "device_name": device_name,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "phase": phase,
        "reference": (
            "moe_combine_reference"
            if is_combine
            else (
                "moe_dispatch_reference"
                if phase in CUTLASS_DISPATCH_PHASES
                else None
            )
        ),
        "routing_distribution": case.routing_distribution,
        "hot_expert_fraction": hot_expert_fraction,
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
    }
    missing = REQUIRED_RESULT_FIELDS - result.keys()
    if missing:
        raise RuntimeError(
            f"benchmark result is missing fields: {sorted(missing)}"
        )
    return result


def measure_cuda(
    function: Callable[[], object],
    warmup_iters: int,
    bench_iters: int,
):
    for _ in range(warmup_iters):
        function()
    torch.cuda.synchronize()

    latencies_ms = []
    for _ in range(bench_iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        latencies_ms.append(start.elapsed_time(end))
    return latencies_ms


def git_metadata():
    def run_git(*args):
        result = subprocess.run(
            ("git", *args),
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    commit = run_git("rev-parse", "HEAD") or "unknown"
    dirty_output = run_git("status", "--porcelain")
    dirty = None if dirty_output is None else bool(dirty_output)
    return commit, dirty


def run_benchmarks(args):
    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    device_name = torch.cuda.get_device_name(device)
    commit, dirty = git_metadata()
    results = []

    with torch.inference_mode():
        for case_index, case in enumerate(selected_cases(args)):
            workload = generate_qwen3_moe_workload(
                case.num_tokens,
                routing_distribution=case.routing_distribution,
                seed=args.seed + case_index,
                dtype=torch.float16,
                device=device,
            )
            dispatched = moe_dispatch_reference(
                workload.hidden_states,
                workload.expert_ids,
                workload.router_weights,
                workload.num_experts,
            )
            expert_outputs = dispatched.hidden_states
            route_positions = dispatched.route_positions.to(torch.int32)
            router_weights = workload.router_weights
            expected = moe_combine_reference(
                expert_outputs,
                route_positions,
                router_weights,
            )

            max_abs_error = None
            mean_abs_error = None
            if "cutlass_combine" in args.phases:
                actual = cutlass_moe_combine(
                    expert_outputs,
                    route_positions,
                    router_weights,
                )
                torch.cuda.synchronize()
                error = (actual.float() - expected).abs()
                max_abs_error = error.max().item()
                mean_abs_error = error.mean().item()
                torch.testing.assert_close(
                    actual.float(),
                    expected,
                    atol=args.atol,
                    rtol=args.rtol,
                )

            cutlass_dispatch_error = None
            block_counts = None
            block_offsets = None
            expert_offsets = None
            if CUTLASS_DISPATCH_PHASES.intersection(args.phases):
                actual_dispatch = cutlass_moe_dispatch(
                    workload.hidden_states,
                    workload.expert_ids,
                    workload.router_weights,
                    workload.num_experts,
                )
                torch.cuda.synchronize()
                dispatch_error = (
                    actual_dispatch.hidden_states.float()
                    - dispatched.hidden_states.float()
                ).abs()
                cutlass_dispatch_error = dispatch_error.max().item()
                torch.testing.assert_close(
                    actual_dispatch.hidden_states,
                    dispatched.hidden_states,
                )
                for actual_tensor, expected_tensor in (
                    (actual_dispatch.expert_ids, dispatched.expert_ids),
                    (actual_dispatch.token_indices, dispatched.token_indices),
                    (actual_dispatch.route_indices, dispatched.route_indices),
                    (actual_dispatch.route_positions, dispatched.route_positions),
                    (actual_dispatch.expert_offsets, dispatched.expert_offsets),
                ):
                    torch.testing.assert_close(
                        actual_tensor.to(torch.int64), expected_tensor
                    )
                torch.testing.assert_close(
                    actual_dispatch.router_weights,
                    dispatched.router_weights,
                )

                block_counts = _launch_cutlass_moe_histogram(
                    workload.expert_ids
                )
                block_offsets, expert_offsets = _launch_cutlass_moe_prefix(
                    block_counts
                )

            histogram = expert_token_histogram(
                workload.expert_ids, workload.num_experts
            )
            hot_expert_fraction = (
                histogram[:QWEN3_MOE_HOT_EXPERTS].sum()
                / histogram.sum()
            ).item()

            functions = {
                "dispatch": lambda: _moe_dispatch_reference_unchecked(
                    workload.hidden_states,
                    workload.expert_ids,
                    workload.router_weights,
                    workload.num_experts,
                ),
                "combine": lambda: _moe_combine_reference_unchecked(
                    expert_outputs,
                    route_positions,
                    router_weights,
                ),
                "cutlass_combine": lambda: _launch_cutlass_moe_combine(
                    expert_outputs,
                    route_positions,
                    router_weights,
                ),
                "cutlass_histogram": lambda: (
                    _launch_cutlass_moe_histogram(workload.expert_ids)
                ),
                "cutlass_prefix": lambda: _launch_cutlass_moe_prefix(
                    block_counts
                ),
                "cutlass_scatter": lambda: _launch_cutlass_moe_scatter(
                    workload.hidden_states,
                    workload.expert_ids,
                    workload.router_weights,
                    block_offsets,
                    expert_offsets,
                ),
                "cutlass_dispatch": lambda: _launch_cutlass_moe_dispatch(
                    workload.hidden_states,
                    workload.expert_ids,
                    workload.router_weights,
                ),
            }
            for phase in args.phases:
                latencies_ms = measure_cuda(
                    functions[phase],
                    args.warmup_iters,
                    args.bench_iters,
                )
                phase_max_error = (
                    max_abs_error if phase == "cutlass_combine" else 0.0
                )
                phase_mean_error = (
                    mean_abs_error if phase == "cutlass_combine" else 0.0
                )
                if phase in CUTLASS_DISPATCH_PHASES:
                    phase_max_error = cutlass_dispatch_error
                    phase_mean_error = dispatch_error.mean().item()
                results.append(
                    build_result(
                        phase=phase,
                        case=case,
                        warmup_iters=args.warmup_iters,
                        bench_iters=args.bench_iters,
                        latencies_ms=latencies_ms,
                        hot_expert_fraction=hot_expert_fraction,
                        max_abs_error=phase_max_error,
                        mean_abs_error=phase_mean_error,
                        device_name=device_name,
                        torch_version=torch.__version__,
                        cuda_version=torch.version.cuda,
                        git_commit=commit,
                        git_dirty=dirty,
                    )
                )

            del workload, dispatched, expert_outputs, route_positions
            del router_weights, expected
            if CUTLASS_DISPATCH_PHASES.intersection(args.phases):
                del actual_dispatch, dispatch_error
                del block_counts, block_offsets, expert_offsets
            torch.cuda.empty_cache()
    return results


def main(argv=None):
    args = parse_args(argv)
    try:
        validate_args(args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.list_cases:
        print(json.dumps(case_manifest(args), indent=2))
        return 0
    if not torch.cuda.is_available():
        print(
            "error: CUDA is required for the MoE benchmark, "
            "but no CUDA device is available",
            file=sys.stderr,
        )
        return 2

    try:
        results = run_benchmarks(args)
    except (RuntimeError, AssertionError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    payload = {"schema_version": 1, "results": results}
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    print(serialized)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
