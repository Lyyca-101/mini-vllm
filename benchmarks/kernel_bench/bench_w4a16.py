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
    _launch_cutlass_grouped_w4a16_dense,
)
from kernels.quant_gemm import dequantize_gptq_reference
from kernels.quant_gemm.cutlass_loader import w4a16_gptq_cutlass
from kernels.quant_gemm.triton_w4a16 import w4a16_gptq_triton


@dataclass(frozen=True)
class W4A16Case:
    name: str
    K: int
    N: int


CASES = {
    case.name: case
    for case in (
        W4A16Case("q_proj", K=2048, N=4096),
        W4A16Case("kv_proj", K=2048, N=512),
        W4A16Case("o_proj", K=4096, N=2048),
        W4A16Case("expert_gate_up", K=2048, N=768),
        W4A16Case("expert_down", K=768, N=2048),
    )
}

# The grouped-kernel dense entry covers the attention projections only; the
# expert cases belong to the grouped bench line.
GROUPED_DENSE_SUPPORTED_CASES = ("q_proj", "kv_proj", "o_proj")

PHASE_KERNEL_NAMES = {
    "dequant": "torch_dequant_to_a16",
    "matmul": "torch_matmul_a16",
    "end_to_end": "torch_dequant_cast_matmul",
    "triton": "triton_w4a16_gptq",
    "cutlass": "w4a16_cutlass_gptq",
    "grouped_dense": "grouped_w4a16_dense",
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="CUDA microbenchmark for PyTorch, Triton, and CuTe W4A16 kernels."
    )
    parser.add_argument(
        "--case",
        dest="cases",
        nargs="+",
        choices=("all", *CASES),
        default=["all"],
    )
    parser.add_argument(
        "--m",
        type=int,
        nargs="+",
        default=[1, 4, 16, 64, 256],
        help="Token counts covering decode and prefill.",
    )
    parser.add_argument(
        "--dtype",
        nargs="+",
        choices=("float16", "bfloat16"),
        default=["float16", "bfloat16"],
    )
    parser.add_argument(
        "--phase",
        dest="phases",
        nargs="+",
        choices=tuple(PHASE_KERNEL_NAMES),
        default=["dequant", "matmul", "end_to_end"],
    )
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--bench-iters", type=int, default=50)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="Print the case manifest without requiring CUDA.",
    )
    return parser.parse_args(argv)


def validate_args(args):
    if any(M <= 0 for M in args.m):
        raise ValueError(f"all M values must be positive, got {args.m}")
    if args.group_size <= 0:
        raise ValueError("--group-size must be positive")
    if args.warmup_iters < 0:
        raise ValueError("--warmup-iters must be non-negative")
    if args.bench_iters <= 0:
        raise ValueError("--bench-iters must be positive")
    if args.device_index < 0:
        raise ValueError("--device-index must be non-negative")
    if ("triton" in args.phases or "cutlass" in args.phases or
            "grouped_dense" in args.phases) and any(
        dtype_name != "float16" for dtype_name in args.dtype
    ):
        raise ValueError("the Triton and CuTe kernels support only float16")

    if "grouped_dense" in args.phases:
        names = list(CASES) if "all" in args.cases else list(args.cases)
        unsupported = [
            name for name in names if name not in GROUPED_DENSE_SUPPORTED_CASES
        ]
        if unsupported:
            raise ValueError(
                "grouped_dense supports only the attention cases "
                f"{GROUPED_DENSE_SUPPORTED_CASES}, got {unsupported}"
            )

    selected_cases = CASES.values() if "all" in args.cases else (
        CASES[name] for name in args.cases
    )
    for case in selected_cases:
        if case.K % 8 != 0 or case.N % 8 != 0:
            raise ValueError(f"{case.name} requires K and N divisible by 8")
        if case.K % args.group_size != 0:
            raise ValueError(
                f"{case.name}: K={case.K} is not divisible by "
                f"group_size={args.group_size}"
            )


def selected_cases(case_names):
    if "all" in case_names:
        return list(CASES.values())
    return [CASES[name] for name in case_names]


def dense_w4a16_useful_bytes(M: int, K: int, N: int, group_size: int) -> int:
    """Minimum DRAM traffic for one dense W4A16 projection launch.

    Counts the full packed int4 weight (a dense projection reads every
    column), per-group zeros/scales, the g_idx, the fp16 activation read,
    and the fp32 output write. Real kernels may still re-read bytes, which
    is exactly what the bandwidth percentage exposes.
    """
    return (
        (K // 8) * N * 4
        + (K // group_size) * (N // 8) * 4
        + (K // group_size) * N * 2
        + K * 4
        + M * K * 2
        + M * N * 4
    )


def measure_read_bandwidth_gb_per_s(
    device,
    size_gb: int = 16,
    warmup_iters: int = 3,
    bench_iters: int = 10,
) -> float | None:
    """Measure the card's achievable read bandwidth with a large reduction.

    This is the yardstick for bandwidth_pct_of_achieved_read: a decode
    dense W4A16 kernel should approach a large fraction of it when
    memory-bound. Mirrors bench_moe_grouped_w4a16.py so the percentages
    are comparable across the two notes.
    """
    if size_gb <= 0:
        return None
    try:
        elements = int(size_gb * 2**30 // 2)
        source = torch.empty(elements, dtype=torch.float16, device=device)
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
    M,
    dtype_name,
    group_size,
    warmup_iters,
    bench_iters,
    latencies_ms,
    device_name,
    torch_version,
    cuda_version,
    git_commit,
    git_dirty,
    useful_bytes=None,
    achieved_read_bandwidth_gb_per_s=None,
):
    latency_avg_ms = statistics.fmean(latencies_ms)
    is_gemm_phase = phase in (
        "matmul", "end_to_end", "triton", "cutlass", "grouped_dense",
    )
    throughput = M * 1000.0 / latency_avg_ms if is_gemm_phase else None
    tflops = (
        2.0 * M * case.N * case.K / (latency_avg_ms * 1e-3) / 1e12
        if is_gemm_phase
        else None
    )
    bandwidth_gb_per_s = None
    if useful_bytes is not None:
        bandwidth_gb_per_s = useful_bytes / (latency_avg_ms * 1e-3) / 1e9
    bandwidth_pct_of_achieved = None
    if (
        bandwidth_gb_per_s is not None
        and achieved_read_bandwidth_gb_per_s
    ):
        # Stored as a percentage (e.g. 8.8 for 8.8%) to match
        # bench_moe_grouped_w4a16.py.
        bandwidth_pct_of_achieved = (
            bandwidth_gb_per_s / achieved_read_bandwidth_gb_per_s * 100.0
        )

    result = {
        "kernel_name": PHASE_KERNEL_NAMES[phase],
        "case_name": f"{case.name}_m{M}",
        "dtype": dtype_name,
        "shape": {
            "M": M,
            "N": case.N,
            "K": case.K,
            "group_size": group_size,
        },
        "warmup_iters": warmup_iters,
        "bench_iters": bench_iters,
        "latency_avg_ms": latency_avg_ms,
        "latency_p50_ms": percentile(latencies_ms, 0.50),
        "latency_p90_ms": percentile(latencies_ms, 0.90),
        "latency_p99_ms": percentile(latencies_ms, 0.99),
        "throughput_tokens_per_s": throughput,
        "bandwidth_gb_per_s": bandwidth_gb_per_s,
        "bandwidth_pct_of_achieved_read": bandwidth_pct_of_achieved,
        "useful_bytes": useful_bytes,
        "tflops": tflops,
        "device_name": device_name,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "phase": phase,
    }
    missing = REQUIRED_RESULT_FIELDS - result.keys()
    if missing:
        raise RuntimeError(
            f"benchmark result is missing fields: {sorted(missing)}"
        )
    return result


def measure_cuda(
    function: Callable[[], torch.Tensor],
    warmup_iters: int,
    bench_iters: int,
):
    output = None
    for _ in range(warmup_iters):
        output = function()
    torch.cuda.synchronize()

    latencies_ms = []
    for _ in range(bench_iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = function()
        end.record()
        end.synchronize()
        latencies_ms.append(start.elapsed_time(end))

    if output is None:
        raise RuntimeError("benchmark function did not produce an output")
    return latencies_ms


def make_inputs(case, M, dtype, group_size, device, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (case.K // 8, case.N),
        dtype=torch.int32,
        device=device,
    )
    qzeros = torch.full(
        (case.K // group_size, case.N // 8),
        0x77777777,
        dtype=torch.int32,
        device=device,
    )
    scales = (
        torch.rand(
            (case.K // group_size, case.N),
            dtype=torch.float16,
            device=device,
        )
        * 0.02
    )
    g_idx = (
        torch.arange(case.K, dtype=torch.int32, device=device) // group_size
    )
    x = torch.randn((M, case.K), dtype=dtype, device=device)
    return x, qweight, qzeros, scales, g_idx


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
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }

    results = []
    achieved_read_bandwidth = measure_read_bandwidth_gb_per_s(device)
    with torch.inference_mode():
        for case_index, case in enumerate(selected_cases(args.cases)):
            for dtype_index, dtype_name in enumerate(args.dtype):
                dtype = dtype_map[dtype_name]
                for M in args.m:
                    seed = args.seed + case_index * 1000 + dtype_index * 100 + M
                    inputs = make_inputs(
                        case,
                        M,
                        dtype,
                        args.group_size,
                        device,
                        seed,
                    )
                    x, qweight, qzeros, scales, g_idx = inputs
                    weight_a16 = None
                    if "matmul" in args.phases:
                        weight_a16 = dequantize_gptq_reference(
                            qweight,
                            qzeros,
                            scales,
                            g_idx,
                        ).to(dtype)
                    torch.cuda.synchronize()

                    functions = {
                        "dequant": lambda: dequantize_gptq_reference(
                            qweight,
                            qzeros,
                            scales,
                            g_idx,
                        ).to(dtype),
                        "matmul": lambda: x @ weight_a16,
                        "end_to_end": lambda: x
                        @ dequantize_gptq_reference(
                            qweight,
                            qzeros,
                            scales,
                            g_idx,
                        ).to(dtype),
                        "triton": lambda: w4a16_gptq_triton(
                            x,
                            qweight,
                            qzeros,
                            scales,
                            g_idx,
                        ),
                        "cutlass": lambda: w4a16_gptq_cutlass(
                            x,
                            qweight,
                            qzeros,
                            scales,
                            g_idx,
                        ),
                        "grouped_dense": lambda: (
                            _launch_cutlass_grouped_w4a16_dense(
                                x,
                                qweight,
                                qzeros,
                                scales,
                                g_idx.to(torch.int32),
                            )
                        ),
                    }
                    for phase in args.phases:
                        latencies_ms = measure_cuda(
                            functions[phase],
                            args.warmup_iters,
                            args.bench_iters,
                        )
                        useful_bytes = None
                        if phase in (
                            "matmul",
                            "end_to_end",
                            "triton",
                            "cutlass",
                            "grouped_dense",
                        ):
                            useful_bytes = dense_w4a16_useful_bytes(
                                M=M,
                                K=case.K,
                                N=case.N,
                                group_size=args.group_size,
                            )
                        results.append(
                            build_result(
                                phase=phase,
                                case=case,
                                M=M,
                                dtype_name=dtype_name,
                                group_size=args.group_size,
                                warmup_iters=args.warmup_iters,
                                bench_iters=args.bench_iters,
                                latencies_ms=latencies_ms,
                                device_name=device_name,
                                torch_version=torch.__version__,
                                cuda_version=torch.version.cuda,
                                git_commit=commit,
                                git_dirty=dirty,
                                useful_bytes=useful_bytes,
                                achieved_read_bandwidth_gb_per_s=(
                                    achieved_read_bandwidth
                                ),
                            )
                        )

                    del inputs, x, qweight, qzeros, scales, g_idx, weight_a16
                    torch.cuda.empty_cache()
    return results, achieved_read_bandwidth


def case_manifest():
    return [
        {"case_name": case.name, "K": case.K, "N": case.N}
        for case in CASES.values()
    ]


def main(argv=None):
    args = parse_args(argv)
    try:
        validate_args(args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.list_cases:
        print(json.dumps(case_manifest(), indent=2))
        return 0

    if not torch.cuda.is_available():
        print(
            "error: CUDA is required for the W4A16 microbenchmark, "
            "but no CUDA device is available",
            file=sys.stderr,
        )
        return 2

    results, achieved_read_bandwidth = run_benchmarks(args)
    payload = {
        "schema_version": 2,
        "achieved_read_bandwidth": {
            "method": "16GB fp16 sum-reduce, best of 10 after 3 warmup",
            "gb_per_s": achieved_read_bandwidth,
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
