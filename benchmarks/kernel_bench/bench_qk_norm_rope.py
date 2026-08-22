"""Benchmark Qwen3 Q/K RMSNorm followed by rotate-half RoPE."""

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
from kernels.attention import qk_norm_rope_reference
from kernels.attention.cutlass_qk_norm_rope_loader import (
    _launch_cutlass_qk_norm_rope,
)
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import RotaryEmbedding
from nanovllm.models.qwen3 import Qwen3Attention

NUM_Q_HEADS = 32
NUM_KV_HEADS = 4
HEAD_DIM = 128
QKV_ROW_STRIDE = (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
Q_WIDTH = NUM_Q_HEADS * HEAD_DIM
K_WIDTH = NUM_KV_HEADS * HEAD_DIM
DTYPE_NAME = "float16"
DEFAULT_TOKENS = [1, 4, 16, 128, 512, 2048]
PHASE_KERNEL_NAMES = {
    "compiled": "nanovllm_compiled_qk_rms_norm_rope",
    "cutlass_norm": "cute_rms_norm_materialize_compiled_rope",
    "cutlass_fused": "cute_qk_rms_norm_rope_fp16_v0",
    "cutlass_backend": "nanovllm_qk_norm_rope_cute_backend",
}
PHASE_IMPLEMENTATIONS = {
    "compiled": "torch_compile",
    "cutlass_norm": "cute_cuda_plus_torch_compile",
    "cutlass_fused": "cute_cuda",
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
class QKNormRoPECase:
    num_tokens: int

    @property
    def name(self) -> str:
        return f"t{self.num_tokens}_q32_kv4_d128_float16"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Qwen3 Q/K RMSNorm + RoPE on realistic QKV split views."
        )
    )
    parser.add_argument("--tokens", type=int, nargs="+", default=DEFAULT_TOKENS)
    parser.add_argument(
        "--phase",
        dest="phases",
        nargs="+",
        choices=tuple(PHASE_KERNEL_NAMES),
        default=list(PHASE_KERNEL_NAMES),
    )
    parser.add_argument("--max-position", type=int, default=4096)
    parser.add_argument("--rope-base", type=float, default=1_000_000.0)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=100)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--atol", type=float, default=5e-3)
    parser.add_argument("--rtol", type=float, default=5e-3)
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
    if args.max_position <= 0:
        raise ValueError("--max-position must be positive")
    if not math.isfinite(args.rope_base) or args.rope_base <= 0:
        raise ValueError("--rope-base must be finite and positive")
    if not math.isfinite(args.eps) or args.eps <= 0:
        raise ValueError("--eps must be finite and positive")
    if args.warmup_iters < 0:
        raise ValueError("--warmup-iters must be non-negative")
    if args.bench_iters <= 0:
        raise ValueError("--bench-iters must be positive")
    if args.device_index < 0:
        raise ValueError("--device-index must be non-negative")
    for name in ("atol", "rtol"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            option = "--" + name.replace("_", "-")
            raise ValueError(f"{option} must be finite and non-negative")


def selected_cases(args):
    return [QKNormRoPECase(tokens) for tokens in args.tokens]


def case_manifest(args):
    return [
        {
            "case_name": case.name,
            "num_tokens": case.num_tokens,
            "num_query_heads": NUM_Q_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "qkv_row_stride": QKV_ROW_STRIDE,
            "input_layout": "qkv_split_view",
            "dtype": DTYPE_NAME,
            "max_position": args.max_position,
            "rope_base": args.rope_base,
            "eps": args.eps,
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
    eps,
    max_position,
    rope_base,
    warmup_iters,
    bench_iters,
    latencies_ms,
    query_error,
    key_error,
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
            "Hq": NUM_Q_HEADS,
            "Hkv": NUM_KV_HEADS,
            "D": HEAD_DIM,
            "qkv_row_stride": QKV_ROW_STRIDE,
            "input_layout": "qkv_split_view",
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
        "reference": "qk_norm_rope_reference",
        "eps": eps,
        "max_position": max_position,
        "rope_base": rope_base,
        "query_max_abs_error": query_error[0],
        "query_mean_abs_error": query_error[1],
        "key_max_abs_error": key_error[0],
        "key_mean_abs_error": key_error[1],
        "max_abs_error": max(query_error[0], key_error[0]),
        "mean_abs_error": (
            query_error[1] * NUM_Q_HEADS
            + key_error[1] * NUM_KV_HEADS
        ) / (NUM_Q_HEADS + NUM_KV_HEADS),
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
            query_flat, key_flat, _ = qkv.split(
                (Q_WIDTH, K_WIDTH, K_WIDTH), dim=-1
            )
            query = query_flat.view(case.num_tokens, NUM_Q_HEADS, HEAD_DIM)
            key = key_flat.view(case.num_tokens, NUM_KV_HEADS, HEAD_DIM)
            if case.num_tokens > 1 and (
                query.stride(0) != QKV_ROW_STRIDE
                or key.stride(0) != QKV_ROW_STRIDE
            ):
                raise RuntimeError("Q/K inputs must preserve QKV row stride")

            query_weight = torch.randn(
                HEAD_DIM,
                dtype=torch.float16,
                device=device,
                generator=generator,
            )
            key_weight = torch.randn(
                HEAD_DIM,
                dtype=torch.float16,
                device=device,
                generator=generator,
            )
            positions = torch.randint(
                args.max_position,
                (case.num_tokens,),
                dtype=torch.int64,
                device=device,
                generator=generator,
            )
            rotary = RotaryEmbedding(
                HEAD_DIM,
                HEAD_DIM,
                args.max_position,
                args.rope_base,
            ).to(device)

            torch_query_norm = RMSNorm(HEAD_DIM, eps=args.eps).to(
                device=device, dtype=torch.float16
            )
            torch_key_norm = RMSNorm(HEAD_DIM, eps=args.eps).to(
                device=device, dtype=torch.float16
            )
            torch_query_norm.weight.copy_(query_weight)
            torch_key_norm.weight.copy_(key_weight)

            cutlass_query_norm = RMSNorm(HEAD_DIM, eps=args.eps).to(
                device=device, dtype=torch.float16
            )
            cutlass_key_norm = RMSNorm(HEAD_DIM, eps=args.eps).to(
                device=device, dtype=torch.float16
            )
            cutlass_query_norm.weight.copy_(query_weight)
            cutlass_key_norm.weight.copy_(key_weight)
            cutlass_query_norm.rms_norm_backend = "cutlass"
            cutlass_key_norm.rms_norm_backend = "cutlass"
            model_attention = Qwen3Attention.__new__(Qwen3Attention)
            torch.nn.Module.__init__(model_attention)
            model_attention.num_heads = NUM_Q_HEADS
            model_attention.num_kv_heads = NUM_KV_HEADS
            model_attention.head_dim = HEAD_DIM
            model_attention.qkv_bias = False
            model_attention.qk_norm_rope_backend = "cutlass"
            model_attention.q_norm = cutlass_query_norm
            model_attention.k_norm = cutlass_key_norm
            model_attention.rotary_emb = rotary

            expected_query, expected_key = qk_norm_rope_reference(
                query,
                key,
                query_weight,
                key_weight,
                positions,
                rotary.cos_sin_cache,
                args.eps,
            )

            def compiled_path():
                return rotary(
                    positions,
                    torch_query_norm(query),
                    torch_key_norm(key),
                )

            def cutlass_norm_path():
                return rotary(
                    positions,
                    cutlass_query_norm(query),
                    cutlass_key_norm(key),
                )

            def cutlass_fused_path():
                return _launch_cutlass_qk_norm_rope(
                    query,
                    key,
                    query_weight,
                    key_weight,
                    positions,
                    rotary.cos_sin_cache,
                    args.eps,
                )

            def cutlass_backend_path():
                return model_attention.apply_qk_norm_rope(
                    positions,
                    query,
                    key,
                )

            functions = {
                "compiled": compiled_path,
                "cutlass_norm": cutlass_norm_path,
                "cutlass_fused": cutlass_fused_path,
                "cutlass_backend": cutlass_backend_path,
            }
            outputs = {phase: functions[phase]() for phase in args.phases}
            torch.cuda.synchronize()
            for phase in args.phases:
                actual_query, actual_key = outputs[phase]
                torch.testing.assert_close(
                    actual_query,
                    expected_query,
                    atol=args.atol,
                    rtol=args.rtol,
                )
                torch.testing.assert_close(
                    actual_key,
                    expected_key,
                    atol=args.atol,
                    rtol=args.rtol,
                )
                query_error = tensor_error(actual_query, expected_query)
                key_error = tensor_error(actual_key, expected_key)
                latencies_ms = measure_cuda(
                    functions[phase],
                    args.warmup_iters,
                    args.bench_iters,
                )
                results.append(
                    build_result(
                        case=case,
                        phase=phase,
                        eps=args.eps,
                        max_position=args.max_position,
                        rope_base=args.rope_base,
                        warmup_iters=args.warmup_iters,
                        bench_iters=args.bench_iters,
                        latencies_ms=latencies_ms,
                        query_error=query_error,
                        key_error=key_error,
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
            "error: CUDA is required for the Q/K RMSNorm + RoPE benchmark, "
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
