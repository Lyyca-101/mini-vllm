"""Microbenchmark Qwen3-MoE GPTQ W4A16 kernels and staging ablations."""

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

from kernels.moe.cutlass_grouped_w4a16_loader import (
    _launch_cutlass_grouped_w4a16,
    _launch_cutlass_grouped_w4a16_down,
    _launch_cutlass_grouped_w4a16_predequantized,
    cutlass_grouped_w4a16,
    cutlass_grouped_w4a16_down,
)
from kernels.moe.grouped_w4a16_reference import (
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
from kernels.quant_gemm.gptq_reference import dequantize_gptq_reference

DTYPE_NAME = "w4a16_gptq_float16"
GROUP_SIZE = 128
ROUTING_DISTRIBUTIONS = ("uniform", "skewed")
PHASE_KERNEL_NAMES = {
    "per_expert": "cutlass_per_expert_w4a16_v0",
    "grouped": "cutlass_moe_grouped_w4a16_v6",
    "predequantized": "cute_moe_grouped_predequantized_ablation_v0",
}
DOWN_PHASE_KERNEL_NAMES = {
    "per_expert": "cutlass_per_expert_w4a16_down_v0",
    "grouped": "cutlass_moe_grouped_w4a16_down_v4",
}
PROJECTIONS = ("gate_up", "down")
PHASE_DTYPES = {
    "per_expert": DTYPE_NAME,
    "grouped": DTYPE_NAME,
    "predequantized": "predequantized_float16",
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
class GroupedW4A16Case:
    num_tokens: int
    routing_distribution: str
    projection: str = "gate_up"

    @property
    def assignments(self) -> int:
        return self.num_tokens * QWEN3_MOE_TOP_K

    @property
    def input_size(self) -> int:
        if self.projection == "gate_up":
            return QWEN3_MOE_HIDDEN_SIZE
        return QWEN3_MOE_INTERMEDIATE_SIZE

    @property
    def output_size(self) -> int:
        if self.projection == "gate_up":
            return QWEN3_MOE_INTERMEDIATE_SIZE
        return QWEN3_MOE_HIDDEN_SIZE

    @property
    def name(self) -> str:
        prefix = "" if self.projection == "gate_up" else "down_"
        return f"{prefix}t{self.num_tokens}_{self.routing_distribution}"


def grouped_w4a16_useful_bytes(
    active_experts: int,
    assignments: int,
    input_size: int,
    output_size: int,
    group_size: int = GROUP_SIZE,
    activation_bytes: int = 2,
) -> int:
    """Minimum DRAM traffic for one grouped W4A16 projection launch.

    Counts the packed int4 weights, per-group scales/zeros, and the g_idx
    slice of every ACTIVE expert plus the input activation read and output
    write. The grouped kernel touches no tiles for inactive experts, so
    inactive weight bytes are excluded; real kernels may still re-read
    bytes, which is exactly what the bandwidth percentage exposes.
    """
    weight_bytes_per_expert = (
        (input_size // 8) * output_size * 4
        + (input_size // group_size) * (output_size // 8) * 4
        + (input_size // group_size) * output_size * activation_bytes
        + input_size * 4
    )
    activation_traffic = (
        assignments * input_size * activation_bytes
        + assignments * output_size * activation_bytes
    )
    return active_experts * weight_bytes_per_expert + activation_traffic


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare per-expert and grouped CuTe W4A16 plus staging ablations."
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
        "--projection",
        choices=PROJECTIONS,
        default="gate_up",
        help="Expert projection shape to benchmark.",
    )
    parser.add_argument(
        "--phase",
        dest="phases",
        nargs="+",
        choices=tuple(PHASE_KERNEL_NAMES),
        default=["per_expert", "grouped"],
    )
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=100)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--rtol", type=float, default=2e-2)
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
    if args.projection == "down" and "predequantized" in args.phases:
        raise ValueError(
            "the predequantized ablation only supports gate_up"
        )


def selected_cases(args):
    return [
        GroupedW4A16Case(tokens, routing, args.projection)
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
            "K": case.input_size,
            "N": case.output_size,
            "group_size": GROUP_SIZE,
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
    achieved_read_bandwidth_gb_per_s=None,
):
    latency_avg_ms = statistics.fmean(latencies_ms)
    flops = (
        2.0
        * case.assignments
        * case.input_size
        * case.output_size
    )
    kernel_names = PHASE_KERNEL_NAMES
    if case.projection == "down":
        kernel_names = DOWN_PHASE_KERNEL_NAMES

    if phase == "predequantized":
        # The ablation reads offline-dequantized FP16 [E, N, K] weights for
        # the active experts instead of packed int4 tensors.
        useful_bytes = (
            active_experts * case.input_size * case.output_size * 2
            + case.assignments
            * (case.input_size + case.output_size)
            * 2
        )
    else:
        useful_bytes = grouped_w4a16_useful_bytes(
            active_experts,
            case.assignments,
            case.input_size,
            case.output_size,
        )
    bandwidth_gb_per_s = (
        useful_bytes / (latency_avg_ms * 1e-3) / 1e9
    )
    bandwidth_pct_of_achieved = None
    if achieved_read_bandwidth_gb_per_s:
        bandwidth_pct_of_achieved = (
            bandwidth_gb_per_s / achieved_read_bandwidth_gb_per_s * 100.0
        )

    result = {
        "kernel_name": kernel_names[phase],
        "case_name": case.name,
        "dtype": PHASE_DTYPES[phase],
        "shape": {
            "T": case.num_tokens,
            "assignments": case.assignments,
            "E": QWEN3_MOE_EXPERTS,
            "K": case.input_size,
            "N": case.output_size,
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
        "bandwidth_gb_per_s": bandwidth_gb_per_s,
        "bandwidth_pct_of_achieved_read": bandwidth_pct_of_achieved,
        "useful_bytes": useful_bytes,
        "active_weight_bytes": useful_bytes - (
            case.assignments
            * (case.input_size + case.output_size)
            * 2
        ),
        "tflops": flops / (latency_avg_ms * 1e-3) / 1e12,
        "device_name": device_name,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "phase": phase,
        "projection": case.projection,
        "reference": "grouped_w4a16_reference",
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


def measure_read_bandwidth_gb_per_s(
    device,
    size_gb: int = 16,
    warmup_iters: int = 3,
    bench_iters: int = 10,
) -> float | None:
    """Measure the card's achievable read bandwidth with a large reduction.

    This is the yardstick for bandwidth_pct_of_achieved_read: a decode
    MoE kernel should approach a large fraction of it when memory-bound.
    """
    if size_gb <= 0:
        return None
    try:
        elements = int(size_gb * 2**30 // 2)
        source = torch.empty(
            elements, dtype=torch.float16, device=device
        )
        source.normal_()
        for _ in range(warmup_iters):
            source.sum()
        torch.cuda.synchronize()
        latencies_s = []
        for _ in range(bench_iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            source.sum()
            end.record()
            end.synchronize()
            latencies_s.append(start.elapsed_time(end) / 1e3)
        del source
        torch.cuda.empty_cache()
        return size_gb / min(latencies_s)
    except RuntimeError:
        return None


def measure_cuda(
    function: Callable[[], torch.Tensor],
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


def make_quantized_weights(device, seed, input_size, output_size):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    experts = QWEN3_MOE_EXPERTS
    groups = input_size // GROUP_SIZE
    qweight = torch.randint(
        0,
        2**31 - 1,
        (experts, input_size // 8, output_size),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    qzeros = torch.randint(
        0,
        2**31 - 1,
        (experts, groups, output_size // 8),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    scales = torch.rand(
        (experts, groups, output_size),
        dtype=torch.float16,
        device=device,
        generator=generator,
    )
    scales.mul_(0.02)
    group_ids = (
        torch.arange(input_size, dtype=torch.int32, device=device)
        // GROUP_SIZE
    )
    g_idx = group_ids.expand(experts, -1).contiguous()
    return qweight, qzeros, scales, g_idx


def make_predequantized_weights(qweight, qzeros, scales, g_idx):
    """Build offline FP16 [E, N, K] weights for the controlled ablation."""
    return torch.stack(
        [
            dequantize_gptq_reference(
                qweight[expert],
                qzeros[expert],
                scales[expert],
                g_idx[expert],
            )
            .to(torch.float16)
            .transpose(0, 1)
            .contiguous()
            for expert in range(qweight.shape[0])
        ],
        dim=0,
    )


def per_expert_w4a16(
    hidden_states,
    qweight,
    qzeros,
    scales,
    g_idx,
    offsets,
):
    module = _get_dense_w4a16_module()
    outputs = []
    for expert, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        if start == end:
            continue
        outputs.append(
            module.w4a16_gptq_cutlass(
                hidden_states[start:end],
                qweight[expert],
                qzeros[expert],
                scales[expert],
                g_idx[expert],
            )
        )
    return torch.cat(outputs, dim=0)


def run_benchmarks(args):
    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    device_name = torch.cuda.get_device_name(device)
    commit, dirty = git_metadata()
    achieved_read_bandwidth = measure_read_bandwidth_gb_per_s(device)
    if args.projection == "gate_up":
        input_size = QWEN3_MOE_HIDDEN_SIZE
        output_size = QWEN3_MOE_INTERMEDIATE_SIZE
        grouped_op = cutlass_grouped_w4a16
        grouped_launch = _launch_cutlass_grouped_w4a16
    else:
        input_size = QWEN3_MOE_INTERMEDIATE_SIZE
        output_size = QWEN3_MOE_HIDDEN_SIZE
        grouped_op = cutlass_grouped_w4a16_down
        grouped_launch = _launch_cutlass_grouped_w4a16_down

    qweight, qzeros, scales, g_idx = make_quantized_weights(
        device, args.seed, input_size, output_size
    )
    predequantized_weights = None
    if "predequantized" in args.phases:
        predequantized_weights = make_predequantized_weights(
            qweight, qzeros, scales, g_idx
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
            dispatched = moe_dispatch_reference(
                workload.hidden_states,
                workload.expert_ids,
                workload.router_weights,
                workload.num_experts,
            )
            offsets = dispatched.expert_offsets.cpu().tolist()
            int_offsets = dispatched.expert_offsets.to(torch.int32)
            if case.projection == "gate_up":
                projection_input = dispatched.hidden_states
            else:
                projection_input = torch.randn(
                    (case.assignments, case.input_size),
                    dtype=torch.float16,
                    device=device,
                    generator=torch.Generator(device=device).manual_seed(
                        args.seed + case_index + 1000
                    ),
                )
            expected = _grouped_w4a16_reference_unchecked(
                projection_input,
                qweight,
                qzeros,
                scales,
                g_idx,
                offsets,
            )
            per_expert_actual = per_expert_w4a16(
                projection_input,
                qweight,
                qzeros,
                scales,
                g_idx,
                offsets,
            )
            grouped_actual = grouped_op(
                projection_input,
                qweight,
                qzeros,
                scales,
                g_idx,
                int_offsets,
            )
            predequantized_actual = None
            if predequantized_weights is not None:
                predequantized_actual = (
                    _launch_cutlass_grouped_w4a16_predequantized(
                        projection_input,
                        predequantized_weights,
                        int_offsets,
                    )
                )
            torch.cuda.synchronize()

            actual_by_phase = {
                "per_expert": per_expert_actual,
                "grouped": grouped_actual,
            }
            if predequantized_actual is not None:
                actual_by_phase["predequantized"] = predequantized_actual
            errors = {}
            for phase, actual in actual_by_phase.items():
                # The grouped (down) kernel stores its epilogue as fp16; the
                # reference stays fp32, so compare after the matching
                # round-to-nearest like the dense bench does.
                if actual.dtype != expected.dtype:
                    actual = actual.to(expected.dtype)
                error = (actual - expected).abs()
                errors[phase] = (error.max().item(), error.mean().item())
                torch.testing.assert_close(
                    actual,
                    expected,
                    atol=args.atol,
                    rtol=args.rtol,
                )

            counts = int_offsets[1:] - int_offsets[:-1]
            active_counts = counts[counts > 0]
            active_experts = active_counts.numel()
            min_expert_tokens = active_counts.min().item()
            max_expert_tokens = active_counts.max().item()
            functions = {
                "per_expert": lambda: per_expert_w4a16(
                    projection_input,
                    qweight,
                    qzeros,
                    scales,
                    g_idx,
                    offsets,
                ),
                "grouped": lambda: grouped_launch(
                    projection_input,
                    qweight,
                    qzeros,
                    scales,
                    g_idx,
                    int_offsets,
                ),
            }
            if predequantized_weights is not None:
                functions["predequantized"] = lambda: (
                    _launch_cutlass_grouped_w4a16_predequantized(
                        projection_input,
                        predequantized_weights,
                        int_offsets,
                    )
                )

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
                        active_experts=active_experts,
                        min_expert_tokens=min_expert_tokens,
                        max_expert_tokens=max_expert_tokens,
                        max_abs_error=max_abs_error,
                        mean_abs_error=mean_abs_error,
                        device_name=device_name,
                        torch_version=torch.__version__,
                        cuda_version=torch.version.cuda,
                        git_commit=commit,
                        git_dirty=dirty,
                        achieved_read_bandwidth_gb_per_s=(
                            achieved_read_bandwidth
                        ),
                    )
                )

            del workload, dispatched, projection_input, expected
            del per_expert_actual, grouped_actual
            del predequantized_actual, actual_by_phase
            del counts, active_counts, int_offsets
            torch.cuda.empty_cache()
    return results, achieved_read_bandwidth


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
            "error: CUDA is required for the grouped W4A16 benchmark, "
            "but no CUDA device is available",
            file=sys.stderr,
        )
        return 2
    try:
        results, achieved_read_bandwidth = run_benchmarks(args)
    except (RuntimeError, AssertionError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    payload = {
        "schema_version": 2,
        "achieved_read_bandwidth": {
            "gb_per_s": achieved_read_bandwidth,
            "method": (
                "fp16 sum-reduce over 16GB, 3 warmup + 10 timed "
                "iterations, minimum latency"
            ),
        },
        "results": results,
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    print(serialized)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
