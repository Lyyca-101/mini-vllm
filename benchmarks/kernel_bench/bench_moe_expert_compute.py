"""Benchmark the complete Qwen3-MoE GPTQ expert compute chain."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.kernel_bench.bench_moe_grouped_w4a16 import (
    GROUP_SIZE,
    ROUTING_DISTRIBUTIONS,
    git_metadata,
    make_quantized_weights,
    measure_cuda,
    percentile,
)
from kernels.moe.cutlass_grouped_w4a16_loader import (
    _launch_cutlass_grouped_w4a16,
    _launch_cutlass_grouped_w4a16_down,
    _launch_cutlass_grouped_w4a16_expert,
    _launch_cutlass_grouped_w4a16_expert_fused,
    _launch_cutlass_grouped_w4a16_gate_up_swiglu,
    _launch_cutlass_grouped_w4a16_gate_up_swiglu_staged,
    _launch_cutlass_moe_swiglu,
)
from kernels.moe.grouped_w4a16_reference import (
    _grouped_w4a16_expert_reference_unchecked,
    _grouped_w4a16_reference_unchecked,
)
from kernels.moe.reference import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_INTERMEDIATE_SIZE,
    QWEN3_MOE_TOP_K,
    generate_qwen3_moe_workload,
    moe_dispatch_reference,
)
from kernels.quant_gemm.cutlass_loader import (
    _get_module as _get_dense_w4a16_module,
)

PHASES = (
    "per_expert_full",
    "gate_up",
    "gate_up_swiglu",
    "fused_gate_up_swiglu",
    "staged_gate_up_swiglu",
    "swiglu",
    "down",
    "full",
    "fused_full",
)
KERNEL_NAMES = {
    "per_expert_full": "cutlass_per_expert_w4a16_mlp_v0",
    "gate_up": "cutlass_moe_grouped_w4a16_gate_up_v3",
    "gate_up_swiglu": "cutlass_moe_gate_up_swiglu_unfused_v0",
    "fused_gate_up_swiglu": "cutlass_moe_gate_up_swiglu_fused_v0",
    "staged_gate_up_swiglu": "cutlass_moe_gate_up_swiglu_staged_v1",
    "swiglu": "cuda_moe_swiglu_fp32_to_fp16_v0",
    "down": "cutlass_moe_grouped_w4a16_down_v1",
    "full": "cutlass_moe_grouped_w4a16_expert_v1",
    "fused_full": "cutlass_moe_grouped_w4a16_expert_fused_v0",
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
class ExpertComputeCase:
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
        description="Benchmark the grouped Qwen3-MoE GPTQ expert MLP."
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
        choices=PHASES,
        default=["per_expert_full", "full"],
    )
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=100)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--atol", type=float, default=1e-1)
    parser.add_argument("--rtol", type=float, default=5e-2)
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
    if not math.isfinite(args.atol) or args.atol < 0:
        raise ValueError("--atol must be finite and non-negative")
    if not math.isfinite(args.rtol) or args.rtol < 0:
        raise ValueError("--rtol must be finite and non-negative")


def selected_cases(args):
    return [
        ExpertComputeCase(tokens, routing)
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
            "hidden_size": QWEN3_MOE_HIDDEN_SIZE,
            "intermediate_size": QWEN3_MOE_INTERMEDIATE_SIZE,
            "top_k": QWEN3_MOE_TOP_K,
            "group_size": GROUP_SIZE,
        }
        for case in selected_cases(args)
    ]


def phase_flops(phase, assignments):
    projection_flops = (
        2.0
        * assignments
        * QWEN3_MOE_HIDDEN_SIZE
        * QWEN3_MOE_INTERMEDIATE_SIZE
    )
    if phase in (
        "gate_up", "gate_up_swiglu", "fused_gate_up_swiglu",
        "staged_gate_up_swiglu"
    ):
        return 2.0 * projection_flops
    if phase == "down":
        return projection_flops
    if phase in ("per_expert_full", "full", "fused_full"):
        return 3.0 * projection_flops
    return None


def build_result(
    *,
    phase,
    case,
    warmup_iters,
    bench_iters,
    latencies_ms,
    active_experts,
    min_expert_tokens,
    max_expert_tokens,
    max_abs_error,
    mean_abs_error,
    device_name,
    torch_version,
    cuda_version,
    git_commit,
    git_dirty,
):
    latency_avg_ms = statistics.fmean(latencies_ms)
    flops = phase_flops(phase, case.assignments)
    result = {
        "kernel_name": KERNEL_NAMES[phase],
        "case_name": case.name,
        "dtype": "w4a16_gptq_float16_fp32_accumulate",
        "shape": {
            "T": case.num_tokens,
            "assignments": case.assignments,
            "E": QWEN3_MOE_EXPERTS,
            "H": QWEN3_MOE_HIDDEN_SIZE,
            "I": QWEN3_MOE_INTERMEDIATE_SIZE,
            "top_k": QWEN3_MOE_TOP_K,
            "group_size": GROUP_SIZE,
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
            None
            if flops is None
            else flops / (latency_avg_ms * 1e-3) / 1e12
        ),
        "device_name": device_name,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "phase": phase,
        "reference": "grouped_w4a16_expert_reference",
        "routing_distribution": case.routing_distribution,
        "active_experts": active_experts,
        "min_expert_tokens": min_expert_tokens,
        "max_expert_tokens": max_expert_tokens,
        "throughput_assignments_per_s": (
            case.assignments * 1000.0 / latency_avg_ms
        ),
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
    }
    missing = REQUIRED_RESULT_FIELDS - result.keys()
    if missing:
        raise RuntimeError(
            f"benchmark result is missing fields: {sorted(missing)}"
        )
    return result


def grouped_gate_up_swiglu(
    hidden_states,
    gate_weights,
    up_weights,
    expert_offsets,
):
    gate = _launch_cutlass_grouped_w4a16(
        hidden_states, *gate_weights, expert_offsets
    )
    up = _launch_cutlass_grouped_w4a16(
        hidden_states, *up_weights, expert_offsets
    )
    return _launch_cutlass_moe_swiglu(gate, up)


def per_expert_full(
    hidden_states,
    gate_weights,
    up_weights,
    down_weights,
    offsets,
):
    module = _get_dense_w4a16_module()
    outputs = []
    for expert, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        if start == end:
            continue
        gate = module.w4a16_gptq_cutlass(
            hidden_states[start:end],
            *(weights[expert] for weights in gate_weights),
        )
        up = module.w4a16_gptq_cutlass(
            hidden_states[start:end],
            *(weights[expert] for weights in up_weights),
        )
        intermediate = _launch_cutlass_moe_swiglu(gate, up)
        outputs.append(
            module.w4a16_gptq_cutlass(
                intermediate,
                *(weights[expert] for weights in down_weights),
            )
        )
    return torch.cat(outputs, dim=0)


def error_stats(actual, expected):
    error = (actual.float() - expected.float()).abs()
    return error.max().item(), error.mean().item()


def run_benchmarks(args):
    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    device_name = torch.cuda.get_device_name(device)
    commit, dirty = git_metadata()
    gate_weights = make_quantized_weights(
        device,
        args.seed,
        QWEN3_MOE_HIDDEN_SIZE,
        QWEN3_MOE_INTERMEDIATE_SIZE,
    )
    up_weights = make_quantized_weights(
        device,
        args.seed + 1,
        QWEN3_MOE_HIDDEN_SIZE,
        QWEN3_MOE_INTERMEDIATE_SIZE,
    )
    down_weights = make_quantized_weights(
        device,
        args.seed + 2,
        QWEN3_MOE_INTERMEDIATE_SIZE,
        QWEN3_MOE_HIDDEN_SIZE,
    )
    results = []

    with torch.inference_mode():
        for case_index, case in enumerate(selected_cases(args)):
            workload = generate_qwen3_moe_workload(
                case.num_tokens,
                routing_distribution=case.routing_distribution,
                seed=args.seed + case_index + 10,
                dtype=torch.float16,
                device=device,
            )
            dispatched = moe_dispatch_reference(
                workload.hidden_states,
                workload.expert_ids,
                workload.router_weights,
                workload.num_experts,
            )
            hidden_states = dispatched.hidden_states
            offsets = dispatched.expert_offsets.cpu().tolist()
            int_offsets = dispatched.expert_offsets.to(torch.int32)

            gate_expected = _grouped_w4a16_reference_unchecked(
                hidden_states,
                *gate_weights,
                offsets,
            )
            up_expected = _grouped_w4a16_reference_unchecked(
                hidden_states,
                *up_weights,
                offsets,
            )
            expected = _grouped_w4a16_expert_reference_unchecked(
                hidden_states,
                gate_weights,
                up_weights,
                down_weights,
                offsets,
            )

            gate_actual = _launch_cutlass_grouped_w4a16(
                hidden_states,
                *gate_weights,
                int_offsets,
            )
            up_actual = _launch_cutlass_grouped_w4a16(
                hidden_states,
                *up_weights,
                int_offsets,
            )
            intermediate_actual = _launch_cutlass_moe_swiglu(
                gate_actual,
                up_actual,
            )
            down_actual = _launch_cutlass_grouped_w4a16_down(
                intermediate_actual,
                *down_weights,
                int_offsets,
            )
            swiglu_expected = (
                torch.nn.functional.silu(gate_actual) * up_actual
            ).to(torch.float16)
            down_expected = _grouped_w4a16_reference_unchecked(
                intermediate_actual,
                *down_weights,
                offsets,
            )
            full_actual = _launch_cutlass_grouped_w4a16_expert(
                hidden_states,
                gate_weights,
                up_weights,
                down_weights,
                int_offsets,
            )
            fused_intermediate_actual = (
                _launch_cutlass_grouped_w4a16_gate_up_swiglu(
                    hidden_states,
                    gate_weights,
                    up_weights,
                    int_offsets,
                )
            )
            staged_intermediate_actual = (
                _launch_cutlass_grouped_w4a16_gate_up_swiglu_staged(
                    hidden_states,
                    gate_weights,
                    up_weights,
                    int_offsets,
                )
            )
            fused_full_actual = (
                _launch_cutlass_grouped_w4a16_expert_fused(
                    hidden_states,
                    gate_weights,
                    up_weights,
                    down_weights,
                    int_offsets,
                )
            )
            per_expert_actual = per_expert_full(
                hidden_states,
                gate_weights,
                up_weights,
                down_weights,
                offsets,
            )
            torch.cuda.synchronize()

            gate_error = error_stats(gate_actual, gate_expected)
            up_error = error_stats(up_actual, up_expected)
            errors = {
                "per_expert_full": error_stats(
                    per_expert_actual,
                    expected,
                ),
                "gate_up": (
                    max(gate_error[0], up_error[0]),
                    (gate_error[1] + up_error[1]) / 2.0,
                ),
                "gate_up_swiglu": error_stats(
                    intermediate_actual,
                    swiglu_expected,
                ),
                "fused_gate_up_swiglu": error_stats(
                    fused_intermediate_actual,
                    swiglu_expected,
                ),
                "staged_gate_up_swiglu": error_stats(
                    staged_intermediate_actual,
                    swiglu_expected,
                ),
                "swiglu": error_stats(
                    intermediate_actual,
                    swiglu_expected,
                ),
                "down": error_stats(down_actual, down_expected),
                "full": error_stats(full_actual, expected),
                "fused_full": error_stats(
                    fused_full_actual,
                    expected,
                ),
            }
            for actual, oracle in (
                (gate_actual, gate_expected),
                (up_actual, up_expected),
                (intermediate_actual, swiglu_expected),
                (fused_intermediate_actual, swiglu_expected),
                (staged_intermediate_actual, swiglu_expected),
                (down_actual, down_expected),
                (per_expert_actual, expected),
                (full_actual, expected),
                (fused_full_actual, expected),
            ):
                torch.testing.assert_close(
                    actual,
                    oracle,
                    atol=args.atol,
                    rtol=args.rtol,
                )

            functions = {
                "per_expert_full": lambda: per_expert_full(
                    hidden_states,
                    gate_weights,
                    up_weights,
                    down_weights,
                    offsets,
                ),
                "gate_up": lambda: (
                    _launch_cutlass_grouped_w4a16(
                        hidden_states,
                        *gate_weights,
                        int_offsets,
                    ),
                    _launch_cutlass_grouped_w4a16(
                        hidden_states,
                        *up_weights,
                        int_offsets,
                    ),
                ),
                "gate_up_swiglu": lambda: grouped_gate_up_swiglu(
                    hidden_states,
                    gate_weights,
                    up_weights,
                    int_offsets,
                ),
                "fused_gate_up_swiglu": lambda: (
                    _launch_cutlass_grouped_w4a16_gate_up_swiglu(
                        hidden_states,
                        gate_weights,
                        up_weights,
                        int_offsets,
                    )
                ),
                "staged_gate_up_swiglu": lambda: (
                    _launch_cutlass_grouped_w4a16_gate_up_swiglu_staged(
                        hidden_states,
                        gate_weights,
                        up_weights,
                        int_offsets,
                    )
                ),
                "swiglu": lambda: _launch_cutlass_moe_swiglu(
                    gate_actual,
                    up_actual,
                ),
                "down": lambda: _launch_cutlass_grouped_w4a16_down(
                    intermediate_actual,
                    *down_weights,
                    int_offsets,
                ),
                "full": lambda: _launch_cutlass_grouped_w4a16_expert(
                    hidden_states,
                    gate_weights,
                    up_weights,
                    down_weights,
                    int_offsets,
                ),
                "fused_full": lambda: (
                    _launch_cutlass_grouped_w4a16_expert_fused(
                        hidden_states,
                        gate_weights,
                        up_weights,
                        down_weights,
                        int_offsets,
                    )
                ),
            }

            counts = int_offsets[1:] - int_offsets[:-1]
            active_counts = counts[counts > 0]
            for phase in args.phases:
                latencies_ms = measure_cuda(
                    functions[phase],
                    args.warmup_iters,
                    args.bench_iters,
                )
                max_abs_error, mean_abs_error = errors[phase]
                results.append(
                    build_result(
                        phase=phase,
                        case=case,
                        warmup_iters=args.warmup_iters,
                        bench_iters=args.bench_iters,
                        latencies_ms=latencies_ms,
                        active_experts=active_counts.numel(),
                        min_expert_tokens=active_counts.min().item(),
                        max_expert_tokens=active_counts.max().item(),
                        max_abs_error=max_abs_error,
                        mean_abs_error=mean_abs_error,
                        device_name=device_name,
                        torch_version=torch.__version__,
                        cuda_version=torch.version.cuda,
                        git_commit=commit,
                        git_dirty=dirty,
                    )
                )

            del workload, dispatched, hidden_states
            del gate_expected, up_expected, swiglu_expected
            del down_expected, expected
            del gate_actual, up_actual, intermediate_actual, down_actual
            del full_actual, fused_intermediate_actual
            del staged_intermediate_actual
            del fused_full_actual, per_expert_actual, counts, active_counts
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
            "error: CUDA is required for the expert compute benchmark, "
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
