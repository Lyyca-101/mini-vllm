"""Benchmark materialized versus indexed Qwen3-MoE dispatch to W4A16."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.kernel_bench.bench_moe_dispatch import (
    git_metadata,
    measure_cuda,
    percentile,
)
from benchmarks.kernel_bench.bench_moe_grouped_w4a16 import (
    GROUP_SIZE,
    make_quantized_weights,
)
from kernels.moe import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_INTERMEDIATE_SIZE,
    QWEN3_MOE_TOP_K,
    generate_qwen3_moe_workload,
)
from kernels.moe.cutlass_grouped_w4a16_loader import (
    _launch_cutlass_grouped_w4a16,
    _launch_cutlass_grouped_w4a16_indexed,
)
from kernels.moe.cutlass_moe_dispatch_loader import (
    _launch_cutlass_moe_dispatch,
    _launch_cutlass_moe_indexed_dispatch,
)

DTYPE_NAME = "float16"
ROUTING_DISTRIBUTIONS = ("uniform", "skewed")
PHASE_KERNEL_NAMES = {
    "materialized_dispatch": "cute_moe_materialized_dispatch_v1",
    "indexed_dispatch": "cute_moe_indexed_dispatch_v0",
    "materialized_gate": "cutlass_moe_grouped_w4a16_v2",
    "indexed_gate": "cutlass_moe_grouped_w4a16_indexed_v0",
    "materialized_full": "cute_dispatch_grouped_w4a16_materialized_v1",
    "indexed_full": "cute_dispatch_grouped_w4a16_indexed_v0",
}
GEMM_PHASES = {
    "materialized_gate",
    "indexed_gate",
    "materialized_full",
    "indexed_full",
}
MATERIALIZED_PHASES = {
    "materialized_dispatch",
    "materialized_full",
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
class IndexedDispatchCase:
    num_tokens: int
    routing_distribution: str

    @property
    def assignments(self) -> int:
        return self.num_tokens * QWEN3_MOE_TOP_K

    @property
    def name(self) -> str:
        return f"t{self.num_tokens}_{self.routing_distribution}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare materialized and indexed dispatch to grouped W4A16."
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
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="Print selected cases without requiring CUDA.",
    )
    return parser.parse_args(argv)


def validate_args(args):
    if any(tokens <= 0 for tokens in args.tokens):
        raise ValueError("all token counts must be positive")
    if args.warmup_iters < 0:
        raise ValueError("--warmup-iters must be non-negative")
    if args.bench_iters <= 0:
        raise ValueError("--bench-iters must be positive")
    if args.device_index < 0:
        raise ValueError("--device-index must be non-negative")


def selected_cases(args):
    return [
        IndexedDispatchCase(tokens, routing)
        for tokens in args.tokens
        for routing in args.routing
    ]


def case_manifest(args):
    return [
        {
            "case_name": case.name,
            "num_tokens": case.num_tokens,
            "assignments": case.assignments,
            "routing_distribution": case.routing_distribution,
            "num_experts": QWEN3_MOE_EXPERTS,
            "top_k": QWEN3_MOE_TOP_K,
            "K": QWEN3_MOE_HIDDEN_SIZE,
            "N": QWEN3_MOE_INTERMEDIATE_SIZE,
            "group_size": GROUP_SIZE,
            "dtype": DTYPE_NAME,
        }
        for case in selected_cases(args)
    ]


def _assert_metadata_equal(indexed, materialized):
    for actual, expected in (
        (indexed.expert_ids, materialized.expert_ids),
        (indexed.token_indices, materialized.token_indices),
        (indexed.route_indices, materialized.route_indices),
        (indexed.route_positions, materialized.route_positions),
        (indexed.router_weights, materialized.router_weights),
        (indexed.expert_offsets, materialized.expert_offsets),
    ):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _materialized_full(
    hidden_states,
    expert_ids,
    router_weights,
    qweight,
    qzeros,
    scales,
    g_idx,
):
    dispatched = _launch_cutlass_moe_dispatch(
        hidden_states,
        expert_ids,
        router_weights,
    )
    return _launch_cutlass_grouped_w4a16(
        dispatched.hidden_states,
        qweight,
        qzeros,
        scales,
        g_idx,
        dispatched.expert_offsets,
    )


def _indexed_full(
    hidden_states,
    expert_ids,
    router_weights,
    qweight,
    qzeros,
    scales,
    g_idx,
):
    metadata = _launch_cutlass_moe_indexed_dispatch(
        expert_ids,
        router_weights,
    )
    return _launch_cutlass_grouped_w4a16_indexed(
        hidden_states,
        metadata.token_indices,
        qweight,
        qzeros,
        scales,
        g_idx,
        metadata.expert_offsets,
    )


def build_result(
    *,
    phase,
    case,
    latencies_ms,
    warmup_iters,
    bench_iters,
    max_abs_error,
    mean_abs_error,
    device_name,
    torch_version,
    cuda_version,
    git_commit,
    git_dirty,
):
    latency_avg_ms = statistics.fmean(latencies_ms)
    flops = (
        2.0
        * case.assignments
        * QWEN3_MOE_HIDDEN_SIZE
        * QWEN3_MOE_INTERMEDIATE_SIZE
    )
    copied_bytes = (
        2 * case.assignments * QWEN3_MOE_HIDDEN_SIZE * 2
        if phase in MATERIALIZED_PHASES
        else 0
    )
    result = {
        "kernel_name": PHASE_KERNEL_NAMES[phase],
        "case_name": case.name,
        "dtype": DTYPE_NAME,
        "shape": {
            "T": case.num_tokens,
            "assignments": case.assignments,
            "E": QWEN3_MOE_EXPERTS,
            "top_k": QWEN3_MOE_TOP_K,
            "K": QWEN3_MOE_HIDDEN_SIZE,
            "N": QWEN3_MOE_INTERMEDIATE_SIZE,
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
            flops / (latency_avg_ms * 1e-3) / 1e12
            if phase in GEMM_PHASES
            else None
        ),
        "device_name": device_name,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "phase": phase,
        "reference": "materialized_dispatch_grouped_w4a16_v2",
        "routing_distribution": case.routing_distribution,
        "throughput_assignments_per_s": (
            case.assignments * 1000.0 / latency_avg_ms
        ),
        "logical_dispatch_hidden_copy_bytes": copied_bytes,
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "metadata_exact": True,
    }
    missing = REQUIRED_RESULT_FIELDS - result.keys()
    if missing:
        raise RuntimeError(
            f"benchmark result is missing fields: {sorted(missing)}"
        )
    return result


def run_benchmarks(args):
    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    device_name = torch.cuda.get_device_name(device)
    commit, dirty = git_metadata()
    qweight, qzeros, scales, g_idx = make_quantized_weights(
        device,
        args.seed,
        QWEN3_MOE_HIDDEN_SIZE,
        QWEN3_MOE_INTERMEDIATE_SIZE,
    )
    results = []

    with torch.inference_mode():
        for case_index, case in enumerate(selected_cases(args)):
            workload = generate_qwen3_moe_workload(
                case.num_tokens,
                routing_distribution=case.routing_distribution,
                seed=args.seed + case_index + 1,
                dtype=torch.float16,
                device=device,
            )
            materialized = _launch_cutlass_moe_dispatch(
                workload.hidden_states,
                workload.expert_ids,
                workload.router_weights,
            )
            indexed = _launch_cutlass_moe_indexed_dispatch(
                workload.expert_ids,
                workload.router_weights,
            )
            materialized_output = _launch_cutlass_grouped_w4a16(
                materialized.hidden_states,
                qweight,
                qzeros,
                scales,
                g_idx,
                materialized.expert_offsets,
            )
            indexed_output = _launch_cutlass_grouped_w4a16_indexed(
                workload.hidden_states,
                indexed.token_indices,
                qweight,
                qzeros,
                scales,
                g_idx,
                indexed.expert_offsets,
            )
            torch.cuda.synchronize()
            _assert_metadata_equal(indexed, materialized)
            error = (indexed_output - materialized_output).abs()
            max_abs_error = error.max().item()
            mean_abs_error = error.mean().item()
            torch.testing.assert_close(
                indexed_output,
                materialized_output,
                atol=0,
                rtol=0,
            )

            functions = {
                "materialized_dispatch": lambda: (
                    _launch_cutlass_moe_dispatch(
                        workload.hidden_states,
                        workload.expert_ids,
                        workload.router_weights,
                    )
                ),
                "indexed_dispatch": lambda: (
                    _launch_cutlass_moe_indexed_dispatch(
                        workload.expert_ids,
                        workload.router_weights,
                    )
                ),
                "materialized_gate": lambda: (
                    _launch_cutlass_grouped_w4a16(
                        materialized.hidden_states,
                        qweight,
                        qzeros,
                        scales,
                        g_idx,
                        materialized.expert_offsets,
                    )
                ),
                "indexed_gate": lambda: (
                    _launch_cutlass_grouped_w4a16_indexed(
                        workload.hidden_states,
                        indexed.token_indices,
                        qweight,
                        qzeros,
                        scales,
                        g_idx,
                        indexed.expert_offsets,
                    )
                ),
                "materialized_full": lambda: _materialized_full(
                    workload.hidden_states,
                    workload.expert_ids,
                    workload.router_weights,
                    qweight,
                    qzeros,
                    scales,
                    g_idx,
                ),
                "indexed_full": lambda: _indexed_full(
                    workload.hidden_states,
                    workload.expert_ids,
                    workload.router_weights,
                    qweight,
                    qzeros,
                    scales,
                    g_idx,
                ),
            }
            for phase in args.phases:
                latencies_ms = measure_cuda(
                    functions[phase],
                    args.warmup_iters,
                    args.bench_iters,
                )
                results.append(
                    build_result(
                        phase=phase,
                        case=case,
                        latencies_ms=latencies_ms,
                        warmup_iters=args.warmup_iters,
                        bench_iters=args.bench_iters,
                        max_abs_error=max_abs_error,
                        mean_abs_error=mean_abs_error,
                        device_name=device_name,
                        torch_version=torch.__version__,
                        cuda_version=torch.version.cuda,
                        git_commit=commit,
                        git_dirty=dirty,
                    )
                )

            del workload, materialized, indexed
            del materialized_output, indexed_output, error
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
            "error: CUDA is required for the indexed dispatch benchmark",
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
