"""Benchmark paged K/V cache writes for realistic Qwen3 layouts."""

from __future__ import annotations

import argparse
import json
import math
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
from kernels.attention.cutlass_kv_cache_write_loader import (
    _launch_cutlass_kv_cache_write,
)
from kernels.attention.kv_cache_write_reference import (
    _kv_cache_write_reference_unchecked,
)
from nanovllm.layers.attention import store_kvcache

NUM_QUERY_HEADS = 32
NUM_KV_HEADS = 4
HEAD_DIM = 128
QKV_ROW_STRIDE = (NUM_QUERY_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
Q_WIDTH = NUM_QUERY_HEADS * HEAD_DIM
KV_WIDTH = NUM_KV_HEADS * HEAD_DIM
DTYPE_NAME = "float16"
DEFAULT_TOKENS = [1, 4, 16, 128, 512, 2048]
PHASE_KERNEL_NAMES = {
    "pytorch": "pytorch_paged_kv_cache_write",
    "triton": "triton_paged_kv_cache_write",
    "cutlass": "cute_paged_kv_cache_write_fp16_v0",
    "cutlass_backend": "nanovllm_kv_cache_write_cute_backend",
}
PHASE_IMPLEMENTATIONS = {
    "pytorch": "torch_advanced_index_assignment",
    "triton": "nanovllm_triton_store_kvcache",
    "cutlass": "cute_cuda_vectorized_128bit",
    "cutlass_backend": "nanovllm_cute_backend",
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
class KVCacheWriteCase:
    num_tokens: int
    block_size: int
    capacity_factor: int

    @property
    def num_blocks(self) -> int:
        required_slots = self.num_tokens * self.capacity_factor
        return max(1, math.ceil(required_slots / self.block_size))

    @property
    def capacity(self) -> int:
        return self.num_blocks * self.block_size

    @property
    def name(self) -> str:
        return (
            f"t{self.num_tokens}_bs{self.block_size}_"
            "kv4_d128_float16"
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark paged K/V cache writes with random unique slots and "
            "realistic Qwen3 key/value strides."
        )
    )
    parser.add_argument("--tokens", type=int, nargs="+", default=DEFAULT_TOKENS)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--capacity-factor", type=int, default=2)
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
    parser.add_argument("--seed", type=int, default=20260910)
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
    if args.block_size <= 0:
        raise ValueError("--block-size must be positive")
    if args.capacity_factor < 1:
        raise ValueError("--capacity-factor must be at least 1")
    if args.warmup_iters < 0:
        raise ValueError("--warmup-iters must be non-negative")
    if args.bench_iters <= 0:
        raise ValueError("--bench-iters must be positive")
    if args.device_index < 0:
        raise ValueError("--device-index must be non-negative")


def selected_cases(args):
    return [
        KVCacheWriteCase(tokens, args.block_size, args.capacity_factor)
        for tokens in args.tokens
    ]


def case_manifest(args):
    return [
        {
            "case_name": case.name,
            "num_tokens": case.num_tokens,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "block_size": case.block_size,
            "num_blocks": case.num_blocks,
            "capacity": case.capacity,
            "key_token_stride": KV_WIDTH,
            "value_token_stride": QKV_ROW_STRIDE,
            "slot_distribution": "random_unique",
            "dtype": DTYPE_NAME,
            "phases": list(args.phases),
        }
        for case in selected_cases(args)
    ]


def tensor_error(actual: torch.Tensor, expected: torch.Tensor):
    error = (actual.float() - expected.float()).abs()
    return error.max().item(), error.mean().item()


def build_result(
    *,
    case,
    phase,
    warmup_iters,
    bench_iters,
    latencies_ms,
    key_error,
    value_error,
    device_name,
    torch_version,
    cuda_version,
    git_commit,
    git_dirty,
):
    latency_avg_ms = math.fsum(latencies_ms) / len(latencies_ms)
    result = {
        "kernel_name": PHASE_KERNEL_NAMES[phase],
        "case_name": case.name,
        "dtype": DTYPE_NAME,
        "shape": {
            "T": case.num_tokens,
            "Hkv": NUM_KV_HEADS,
            "D": HEAD_DIM,
            "block_size": case.block_size,
            "num_blocks": case.num_blocks,
            "capacity": case.capacity,
            "key_token_stride": KV_WIDTH,
            "value_token_stride": QKV_ROW_STRIDE,
            "slot_distribution": "random_unique",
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
        "tflops": None,
        "device_name": device_name,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "phase": phase,
        "implementation": PHASE_IMPLEMENTATIONS[phase],
        "reference": "kv_cache_write_reference",
        "key_max_abs_error": key_error[0],
        "key_mean_abs_error": key_error[1],
        "value_max_abs_error": value_error[0],
        "value_mean_abs_error": value_error[1],
        "max_abs_error": max(key_error[0], value_error[0]),
        "mean_abs_error": (key_error[1] + value_error[1]) / 2,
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
    results = []

    with torch.inference_mode():
        for case_index, case in enumerate(selected_cases(args)):
            generator = torch.Generator(device=device)
            generator.manual_seed(args.seed + case_index)
            qkv = torch.randn(
                (case.num_tokens, QKV_ROW_STRIDE),
                dtype=torch.float16,
                device=device,
                generator=generator,
            )
            _, key_flat, value_flat = qkv.split(
                (Q_WIDTH, KV_WIDTH, KV_WIDTH), dim=-1
            )
            key = key_flat.view(
                case.num_tokens, NUM_KV_HEADS, HEAD_DIM
            ).contiguous()
            value = value_flat.view(
                case.num_tokens, NUM_KV_HEADS, HEAD_DIM
            )
            if key.stride(0) != KV_WIDTH:
                raise RuntimeError("key input must be contiguous after RoPE")
            if case.num_tokens > 1 and value.stride(0) != QKV_ROW_STRIDE:
                raise RuntimeError("value input must preserve QKV row stride")

            cache_shape = (
                case.num_blocks,
                case.block_size,
                NUM_KV_HEADS,
                HEAD_DIM,
            )
            initial_key_cache = torch.randn(
                cache_shape,
                dtype=torch.float16,
                device=device,
                generator=generator,
            )
            initial_value_cache = torch.randn(
                cache_shape,
                dtype=torch.float16,
                device=device,
                generator=generator,
            )
            slot_mapping = torch.randperm(
                case.capacity,
                dtype=torch.int64,
                device=device,
                generator=generator,
            )[: case.num_tokens].to(torch.int32)

            expected_key_cache = initial_key_cache.clone()
            expected_value_cache = initial_value_cache.clone()
            _kv_cache_write_reference_unchecked(
                key,
                value,
                expected_key_cache,
                expected_value_cache,
                slot_mapping,
            )

            phase_caches = {
                phase: (
                    initial_key_cache.clone(),
                    initial_value_cache.clone(),
                )
                for phase in args.phases
            }

            def pytorch_path():
                return _kv_cache_write_reference_unchecked(
                    key,
                    value,
                    *phase_caches["pytorch"],
                    slot_mapping,
                )

            def triton_path():
                store_kvcache(
                    key,
                    value,
                    *phase_caches["triton"],
                    slot_mapping,
                )
                return phase_caches["triton"]

            def cutlass_path():
                return _launch_cutlass_kv_cache_write(
                    key,
                    value,
                    *phase_caches["cutlass"],
                    slot_mapping,
                )

            def cutlass_backend_path():
                store_kvcache(
                    key,
                    value,
                    *phase_caches["cutlass_backend"],
                    slot_mapping,
                    backend="cutlass",
                )
                return phase_caches["cutlass_backend"]

            functions = {
                "pytorch": pytorch_path,
                "triton": triton_path,
                "cutlass": cutlass_path,
                "cutlass_backend": cutlass_backend_path,
            }
            for phase in args.phases:
                actual_key_cache, actual_value_cache = functions[phase]()
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    actual_key_cache,
                    expected_key_cache,
                    atol=0,
                    rtol=0,
                )
                torch.testing.assert_close(
                    actual_value_cache,
                    expected_value_cache,
                    atol=0,
                    rtol=0,
                )
                key_error = tensor_error(
                    actual_key_cache,
                    expected_key_cache,
                )
                value_error = tensor_error(
                    actual_value_cache,
                    expected_value_cache,
                )
                latencies_ms = measure_cuda(
                    functions[phase],
                    args.warmup_iters,
                    args.bench_iters,
                )
                results.append(
                    build_result(
                        case=case,
                        phase=phase,
                        warmup_iters=args.warmup_iters,
                        bench_iters=args.bench_iters,
                        latencies_ms=latencies_ms,
                        key_error=key_error,
                        value_error=value_error,
                        device_name=device_name,
                        torch_version=torch.__version__,
                        cuda_version=torch.version.cuda,
                        git_commit=commit,
                        git_dirty=dirty,
                    )
                )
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
            "error: CUDA is required for the paged K/V cache write "
            "benchmark, but no CUDA device is available",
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
