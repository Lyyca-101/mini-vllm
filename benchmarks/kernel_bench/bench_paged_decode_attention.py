"""Microbenchmark FlashAttention and CuTe paged GQA decode attention."""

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

from kernels.attention.cutlass_paged_decode_loader import (
    _launch_paged_decode_attention_cutlass,
)

NUM_Q_HEADS = 32
NUM_KV_HEADS = 4
HEAD_DIM = 128
DTYPE_NAME = "float16"

PHASE_KERNEL_NAMES = {
    "flash": "flash_attn_with_kvcache",
    "cutlass": "cutlass_paged_decode_v1g_adaptive_partition",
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
class PagedDecodeCase:
    batch: int
    context_len: int
    block_size: int

    @property
    def name(self) -> str:
        return f"b{self.batch}_ctx{self.context_len}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare FlashAttention and CuTe on Qwen3 paged decode shapes."
        )
    )
    parser.add_argument(
        "--batch",
        type=int,
        nargs="+",
        default=[1, 4, 8, 16, 32],
        help="Decode batch sizes.",
    )
    parser.add_argument(
        "--context-len",
        type=int,
        nargs="+",
        default=[128, 512, 2048, 4096, 8192],
        help="KV context lengths.",
    )
    parser.add_argument(
        "--phase",
        dest="phases",
        nargs="+",
        choices=tuple(PHASE_KERNEL_NAMES),
        default=list(PHASE_KERNEL_NAMES),
    )
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=100)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument(
        "--atol",
        type=float,
        default=2e-2,
        help="Absolute tolerance for CuTe versus FlashAttention.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=2e-2,
        help="Relative tolerance for CuTe versus FlashAttention.",
    )
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="Print the selected case manifest without requiring CUDA.",
    )
    return parser.parse_args(argv)


def validate_args(args):
    if any(batch <= 0 for batch in args.batch):
        raise ValueError(f"all batch sizes must be positive, got {args.batch}")
    if any(context <= 0 for context in args.context_len):
        raise ValueError(
            f"all context lengths must be positive, got {args.context_len}"
        )
    if args.block_size <= 0:
        raise ValueError("--block-size must be positive")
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
        PagedDecodeCase(batch, context_len, args.block_size)
        for batch in args.batch
        for context_len in args.context_len
    ]


def case_manifest(args):
    return [
        {
            "case_name": case.name,
            "batch": case.batch,
            "context_len": case.context_len,
            "block_size": case.block_size,
            "num_q_heads": NUM_Q_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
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
    max_abs_error,
    mean_abs_error,
    device_name,
    torch_version,
    cuda_version,
    flash_attn_version,
    git_commit,
    git_dirty,
):
    latency_avg_ms = statistics.fmean(latencies_ms)
    throughput = case.batch * 1000.0 / latency_avg_ms
    flops = (
        4.0
        * case.batch
        * NUM_Q_HEADS
        * case.context_len
        * HEAD_DIM
    )
    result = {
        "kernel_name": PHASE_KERNEL_NAMES[phase],
        "case_name": case.name,
        "dtype": DTYPE_NAME,
        "shape": {
            "B": case.batch,
            "Hq": NUM_Q_HEADS,
            "Hkv": NUM_KV_HEADS,
            "D": HEAD_DIM,
            "context_len": case.context_len,
            "block_size": case.block_size,
        },
        "warmup_iters": warmup_iters,
        "bench_iters": bench_iters,
        "latency_avg_ms": latency_avg_ms,
        "latency_p50_ms": percentile(latencies_ms, 0.50),
        "latency_p90_ms": percentile(latencies_ms, 0.90),
        "latency_p99_ms": percentile(latencies_ms, 0.99),
        "throughput_tokens_per_s": throughput,
        "bandwidth_gb_per_s": None,
        "tflops": flops / (latency_avg_ms * 1e-3) / 1e12,
        "device_name": device_name,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "phase": phase,
        "reference": "flash_attn_with_kvcache",
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "flash_attn_version": flash_attn_version,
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


def make_inputs(case, device, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    blocks_per_sequence = math.ceil(case.context_len / case.block_size)
    active_block_count = case.batch * blocks_per_sequence
    num_blocks = active_block_count + max(8, case.batch)
    physical_blocks = torch.randperm(
        num_blocks, dtype=torch.int64, device=device
    )[:active_block_count]
    block_tables = physical_blocks.reshape(
        case.batch, blocks_per_sequence
    ).to(torch.int32)
    context_lens = torch.full(
        (case.batch,),
        case.context_len,
        dtype=torch.int32,
        device=device,
    )
    query = torch.randn(
        (case.batch, NUM_Q_HEADS, HEAD_DIM),
        dtype=torch.float16,
        device=device,
    )
    cache_shape = (
        num_blocks,
        case.block_size,
        NUM_KV_HEADS,
        HEAD_DIM,
    )
    key_cache = torch.randn(
        cache_shape, dtype=torch.float16, device=device
    )
    value_cache = torch.randn(
        cache_shape, dtype=torch.float16, device=device
    )
    return query, key_cache, value_cache, block_tables, context_lens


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


def _load_flash_attention():
    try:
        import flash_attn
        from flash_attn import flash_attn_with_kvcache
    except ImportError as error:
        raise RuntimeError(
            "FlashAttention is required for this comparison benchmark"
        ) from error
    return flash_attn.__version__, flash_attn_with_kvcache


def run_benchmarks(args):
    flash_attn_version, flash_attn_with_kvcache = _load_flash_attention()
    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    device_name = torch.cuda.get_device_name(device)
    commit, dirty = git_metadata()
    scale = 1.0 / math.sqrt(HEAD_DIM)

    results = []
    with torch.inference_mode():
        for case_index, case in enumerate(selected_cases(args)):
            inputs = make_inputs(case, device, args.seed + case_index)
            query, key_cache, value_cache, block_tables, context_lens = inputs

            def run_flash():
                return flash_attn_with_kvcache(
                    query.unsqueeze(1),
                    key_cache,
                    value_cache,
                    cache_seqlens=context_lens,
                    block_table=block_tables,
                    softmax_scale=scale,
                    causal=True,
                ).squeeze(1)

            def run_cutlass():
                return _launch_paged_decode_attention_cutlass(
                    query,
                    key_cache,
                    value_cache,
                    block_tables,
                    context_lens,
                    scale,
                )

            flash_output = run_flash()
            cutlass_output = run_cutlass()
            torch.cuda.synchronize()
            error = (cutlass_output.float() - flash_output.float()).abs()
            max_abs_error = error.max().item()
            mean_abs_error = error.mean().item()
            torch.testing.assert_close(
                cutlass_output.float(),
                flash_output.float(),
                atol=args.atol,
                rtol=args.rtol,
            )

            functions = {
                "flash": run_flash,
                "cutlass": run_cutlass,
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
                        warmup_iters=args.warmup_iters,
                        bench_iters=args.bench_iters,
                        latencies_ms=latencies_ms,
                        max_abs_error=max_abs_error,
                        mean_abs_error=mean_abs_error,
                        device_name=device_name,
                        torch_version=torch.__version__,
                        cuda_version=torch.version.cuda,
                        flash_attn_version=flash_attn_version,
                        git_commit=commit,
                        git_dirty=dirty,
                    )
                )

            del inputs
            del query, key_cache, value_cache, block_tables, context_lens
            del flash_output, cutlass_output, error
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
            "error: CUDA is required for the paged decode benchmark, "
            "but no CUDA device is available",
            file=sys.stderr,
        )
        return 2

    try:
        results = run_benchmarks(args)
    except (RuntimeError, AssertionError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    payload = {
        "schema_version": 1,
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
