"""Benchmark Qwen3 RMSNorm reference, compiled, and CuTe CUDA paths."""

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
from nanovllm.layers.layernorm import RMSNorm
from kernels.norm import (
    QWEN3_HEAD_DIM,
    QWEN3_HIDDEN_SIZE,
    add_rms_norm_reference,
    rms_norm_reference,
)
from kernels.norm.cutlass_rms_norm_loader import (
    _launch_cutlass_add_rms_norm,
    _launch_cutlass_rms_norm,
)

DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
PHASE_KERNEL_NAMES = {
    "rms": "pytorch_rms_norm_reference",
    "add_rms": "pytorch_add_rms_norm_reference",
    "compiled_rms": "nanovllm_compiled_rms_norm",
    "compiled_add_rms": "nanovllm_compiled_add_rms_norm",
    "cutlass_rms": "cute_rms_norm_fp16_v0",
    "cutlass_add_rms": "cute_add_rms_norm_fp16_v0",
}
DEFAULT_TOKENS = [1, 4, 16, 128, 512, 2048]
DEFAULT_HIDDEN_SIZES = [QWEN3_HEAD_DIM, QWEN3_HIDDEN_SIZE]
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
class RMSNormCase:
    num_tokens: int
    hidden_size: int
    dtype_name: str

    @property
    def name(self) -> str:
        return (
            f"t{self.num_tokens}_h{self.hidden_size}_{self.dtype_name}"
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Benchmark Qwen3 RMSNorm baseline and CuTe CUDA phases."
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=DEFAULT_TOKENS,
    )
    parser.add_argument(
        "--hidden-size",
        dest="hidden_sizes",
        type=int,
        nargs="+",
        default=DEFAULT_HIDDEN_SIZES,
    )
    parser.add_argument(
        "--dtype",
        dest="dtypes",
        nargs="+",
        choices=tuple(DTYPES),
        default=["float16"],
    )
    parser.add_argument(
        "--phase",
        dest="phases",
        nargs="+",
        choices=tuple(PHASE_KERNEL_NAMES),
        default=list(PHASE_KERNEL_NAMES),
    )
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=100)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--rtol", type=float, default=2e-3)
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
    if any(hidden_size <= 0 for hidden_size in args.hidden_sizes):
        raise ValueError("all hidden sizes must be positive")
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

    uses_cutlass = any(
        phase.startswith("cutlass_") for phase in args.phases
    )
    if uses_cutlass and any(
        dtype_name != "float16" for dtype_name in args.dtypes
    ):
        raise ValueError("CuTe RMSNorm V0 phases require --dtype float16")
    if uses_cutlass and any(
        hidden_size not in (QWEN3_HEAD_DIM, QWEN3_HIDDEN_SIZE)
        for hidden_size in args.hidden_sizes
    ):
        raise ValueError("CuTe RMSNorm V0 phases require H=128 or H=2048")

def selected_cases(args):
    return [
        RMSNormCase(num_tokens, hidden_size, dtype_name)
        for num_tokens in args.tokens
        for hidden_size in args.hidden_sizes
        for dtype_name in args.dtypes
    ]


def case_manifest(args):
    return [
        {
            "case_name": case.name,
            "num_tokens": case.num_tokens,
            "hidden_size": case.hidden_size,
            "dtype": case.dtype_name,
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
    warmup_iters,
    bench_iters,
    latencies_ms,
    max_abs_error,
    mean_abs_error,
    residual_max_abs_error,
    residual_mean_abs_error,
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
        "dtype": case.dtype_name,
        "shape": {
            "T": case.num_tokens,
            "H": case.hidden_size,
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
        "implementation": (
            "torch_compile"
            if phase.startswith("compiled_")
            else (
                "cute_cuda"
                if phase.startswith("cutlass_")
                else "pytorch_eager"
            )
        ),
        "reference": "independent_fp32_rms_norm_oracle",
        "eps": eps,
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "residual_max_abs_error": residual_max_abs_error,
        "residual_mean_abs_error": residual_mean_abs_error,
    }
    missing = REQUIRED_RESULT_FIELDS - result.keys()
    if missing:
        raise RuntimeError(
            f"benchmark result is missing fields: {sorted(missing)}"
        )
    return result


def _independent_oracle(x, residual, weight, eps):
    summed = x.float() + residual.float()
    inverse_rms = torch.rsqrt(
        (summed * summed).sum(dim=-1, keepdim=True) / x.shape[-1]
        + eps
    )
    normalized = (summed * inverse_rms).to(x.dtype) * weight
    return normalized, summed.to(x.dtype)


def run_benchmarks(args):
    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    device_name = torch.cuda.get_device_name(device)
    commit, dirty = git_metadata()
    results = []
    needs_cutlass = any(
        phase.startswith("cutlass_") for phase in args.phases
    )

    with torch.inference_mode():
        for case_index, case in enumerate(selected_cases(args)):
            dtype = DTYPES[case.dtype_name]
            generator = torch.Generator(device=device)
            generator.manual_seed(args.seed + case_index)
            x = torch.randn(
                (case.num_tokens, case.hidden_size),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            residual = torch.randn(
                x.shape,
                dtype=dtype,
                device=device,
                generator=generator,
            )
            weight = torch.randn(
                (case.hidden_size,),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            expected_add, expected_residual = _independent_oracle(
                x,
                residual,
                weight,
                args.eps,
            )
            rms_output = rms_norm_reference(x, weight, args.eps)
            rms_variance = x.float().square().mean(dim=-1, keepdim=True)
            expected_rms = (
                x.float() * torch.rsqrt(rms_variance + args.eps)
            ).to(dtype) * weight
            add_output = add_rms_norm_reference(
                x,
                residual,
                weight,
                args.eps,
            )
            compiled_norm = RMSNorm(case.hidden_size, eps=args.eps).to(
                device=device,
                dtype=dtype,
            )
            compiled_norm.weight.copy_(weight)
            compiled_rms_output = compiled_norm(x)
            compiled_add_output = compiled_norm(x, residual)
            cutlass_rms_output = None
            cutlass_add_output = None
            if needs_cutlass:
                cutlass_rms_output = _launch_cutlass_rms_norm(
                    x, weight, args.eps
                )
                cutlass_add_output = _launch_cutlass_add_rms_norm(
                    x, residual, weight, args.eps
                )
            torch.cuda.synchronize()
            torch.testing.assert_close(
                rms_output,
                expected_rms,
                atol=args.atol,
                rtol=args.rtol,
            )
            torch.testing.assert_close(
                add_output.normalized,
                expected_add,
                atol=args.atol,
                rtol=args.rtol,
            )
            torch.testing.assert_close(
                add_output.residual,
                expected_residual,
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                compiled_rms_output,
                expected_rms,
                atol=args.atol,
                rtol=args.rtol,
            )
            torch.testing.assert_close(
                compiled_add_output[0],
                expected_add,
                atol=args.atol,
                rtol=args.rtol,
            )
            torch.testing.assert_close(
                compiled_add_output[1],
                expected_residual,
                atol=0,
                rtol=0,
            )

            if needs_cutlass:
                torch.testing.assert_close(
                    cutlass_rms_output,
                    expected_rms,
                    atol=args.atol,
                    rtol=args.rtol,
                )
                torch.testing.assert_close(
                    cutlass_add_output[0],
                    expected_add,
                    atol=args.atol,
                    rtol=args.rtol,
                )
                torch.testing.assert_close(
                    cutlass_add_output[1],
                    expected_residual,
                    atol=0,
                    rtol=0,
                )

            for phase in args.phases:
                if phase == "rms":
                    function = lambda: rms_norm_reference(
                        x,
                        weight,
                        args.eps,
                    )
                    output_error = tensor_error(rms_output, expected_rms)
                    residual_error = (0.0, 0.0)
                elif phase == "add_rms":
                    function = lambda: add_rms_norm_reference(
                        x,
                        residual,
                        weight,
                        args.eps,
                    )
                    output_error = tensor_error(
                        add_output.normalized,
                        expected_add,
                    )
                    residual_error = tensor_error(
                        add_output.residual,
                        expected_residual,
                    )
                elif phase == "compiled_rms":
                    function = lambda: compiled_norm(x)
                    output_error = tensor_error(
                        compiled_rms_output,
                        expected_rms,
                    )
                    residual_error = (0.0, 0.0)
                elif phase == "compiled_add_rms":
                    function = lambda: compiled_norm(x, residual)
                    output_error = tensor_error(
                        compiled_add_output[0],
                        expected_add,
                    )
                    residual_error = tensor_error(
                        compiled_add_output[1],
                        expected_residual,
                    )
                elif phase == "cutlass_rms":
                    function = lambda: _launch_cutlass_rms_norm(
                        x,
                        weight,
                        args.eps,
                    )
                    output_error = tensor_error(
                        cutlass_rms_output,
                        expected_rms,
                    )
                    residual_error = (0.0, 0.0)
                else:
                    function = lambda: _launch_cutlass_add_rms_norm(
                        x,
                        residual,
                        weight,
                        args.eps,
                    )
                    output_error = tensor_error(
                        cutlass_add_output[0],
                        expected_add,
                    )
                    residual_error = tensor_error(
                        cutlass_add_output[1],
                        expected_residual,
                    )
                latencies_ms = measure_cuda(
                    function,
                    args.warmup_iters,
                    args.bench_iters,
                )
                results.append(
                    build_result(
                        case=case,
                        phase=phase,
                        eps=args.eps,
                        warmup_iters=args.warmup_iters,
                        bench_iters=args.bench_iters,
                        latencies_ms=latencies_ms,
                        max_abs_error=output_error[0],
                        mean_abs_error=output_error[1],
                        residual_max_abs_error=residual_error[0],
                        residual_mean_abs_error=residual_error[1],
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
            "error: CUDA is required for the RMSNorm benchmark, "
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
