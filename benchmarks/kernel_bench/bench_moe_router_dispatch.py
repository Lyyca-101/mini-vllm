"""Benchmark the joint Qwen3-MoE Router V1 to dispatch V1 path."""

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

from benchmarks.kernel_bench.bench_moe_dispatch import (
    git_metadata,
    measure_cuda,
    percentile,
)
from benchmarks.kernel_bench.bench_moe_router import (
    ROUTER_WEIGHT_STD,
    route_oracle,
    tensor_error,
)
from kernels.moe import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_TOP_K,
    moe_router_reference,
    router_topk_match,
)
from kernels.moe.cutlass_moe_dispatch_loader import (
    _launch_cutlass_moe_dispatch,
)
from kernels.moe.cutlass_moe_router_dispatch import (
    _launch_cutlass_moe_router_dispatch,
)
from kernels.moe.cutlass_moe_router_loader import (
    _launch_cutlass_moe_router,
)
from kernels.moe.reference import _moe_dispatch_reference_unchecked

DTYPE_NAME = "float16"
PHASE_KERNEL_NAMES = {
    "pytorch": "pytorch_qwen3_moe_router_dispatch_reference",
    "router": "cutlass_qwen3_moe_router_v1",
    "dispatch": "cute_qwen3_moe_dispatch_v1_fp16_weights",
    "full": "cutlass_qwen3_moe_router_dispatch_v1",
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
class RouterDispatchCase:
    num_tokens: int

    @property
    def name(self) -> str:
        return f"t{self.num_tokens}_{DTYPE_NAME}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Benchmark joint Qwen3-MoE Router V1 and dispatch V1.",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 4, 16, 128, 512, 2048, 4096],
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
    parser.add_argument("--seed", type=int, default=20260905)
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--logits-atol", type=float, default=1e-2)
    parser.add_argument("--logits-rtol", type=float, default=2e-3)
    parser.add_argument(
        "--min-topk-set-match",
        type=float,
        default=0.99,
    )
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
    for name in ("atol", "rtol", "logits_atol", "logits_rtol"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            option = "--" + name.replace("_", "-")
            raise ValueError(f"{option} must be finite and non-negative")
    if not 0.0 <= args.min_topk_set_match <= 1.0:
        raise ValueError("--min-topk-set-match must be in [0, 1]")


def selected_cases(args):
    return [RouterDispatchCase(tokens) for tokens in args.tokens]


def case_manifest(args):
    return [
        {
            "case_name": case.name,
            "num_tokens": case.num_tokens,
            "hidden_size": QWEN3_MOE_HIDDEN_SIZE,
            "num_experts": QWEN3_MOE_EXPERTS,
            "top_k": QWEN3_MOE_TOP_K,
            "dtype": DTYPE_NAME,
            "normalize_topk": True,
            "synthetic_router_weight_std": ROUTER_WEIGHT_STD,
        }
        for case in selected_cases(args)
    ]


def _pytorch_router_dispatch(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
):
    router = moe_router_reference(hidden_states, router_weight)
    return _moe_dispatch_reference_unchecked(
        hidden_states,
        router.expert_ids,
        router.router_weights,
        QWEN3_MOE_EXPERTS,
    )


def _assert_dispatch_equal(actual, expected):
    torch.testing.assert_close(
        actual.hidden_states,
        expected.hidden_states,
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        actual.router_weights,
        expected.router_weights,
        atol=0,
        rtol=0,
    )
    for actual_tensor, expected_tensor in (
        (actual.expert_ids, expected.expert_ids),
        (actual.token_indices, expected.token_indices),
        (actual.route_indices, expected.route_indices),
        (actual.route_positions, expected.route_positions),
        (actual.expert_offsets, expected.expert_offsets),
    ):
        torch.testing.assert_close(
            actual_tensor.to(torch.int64),
            expected_tensor,
            atol=0,
            rtol=0,
        )


def build_result(
    *,
    phase,
    case,
    warmup_iters,
    bench_iters,
    latencies_ms,
    logits_error,
    weights_error,
    set_match_rate,
    order_match_rate,
    dispatch_hidden_error,
    dispatch_weight_error,
    device_name,
    torch_version,
    cuda_version,
    git_commit,
    git_dirty,
):
    latency_avg_ms = statistics.fmean(latencies_ms)
    contains_router_gemm = phase in ("pytorch", "router", "full")
    router_gemm_flops = (
        2.0
        * case.num_tokens
        * QWEN3_MOE_HIDDEN_SIZE
        * QWEN3_MOE_EXPERTS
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
            "normalize_topk": True,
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
            router_gemm_flops / (latency_avg_ms * 1e-3) / 1e12
            if contains_router_gemm
            else None
        ),
        "device_name": device_name,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "phase": phase,
        "reference": "pytorch_router_plus_stable_dispatch",
        "logits_max_abs_error": logits_error[0],
        "logits_mean_abs_error": logits_error[1],
        "router_weight_max_abs_error": weights_error[0],
        "router_weight_mean_abs_error": weights_error[1],
        "topk_set_match_rate": set_match_rate,
        "topk_order_match_rate": order_match_rate,
        "dispatch_hidden_max_abs_error": dispatch_hidden_error[0],
        "dispatch_hidden_mean_abs_error": dispatch_hidden_error[1],
        "dispatch_weight_max_abs_error": dispatch_weight_error[0],
        "dispatch_weight_mean_abs_error": dispatch_weight_error[1],
        "dispatch_metadata_exact": True,
        "router_dispatch_weight_dtype": DTYPE_NAME,
        "synthetic_router_weight_std": ROUTER_WEIGHT_STD,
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
            hidden_states = torch.randn(
                (case.num_tokens, QWEN3_MOE_HIDDEN_SIZE),
                dtype=torch.float16,
                device=device,
                generator=generator,
            )
            router_weight = torch.randn(
                (QWEN3_MOE_EXPERTS, QWEN3_MOE_HIDDEN_SIZE),
                dtype=torch.float16,
                device=device,
                generator=generator,
            )
            router_weight.mul_(ROUTER_WEIGHT_STD)

            expected_router = moe_router_reference(
                hidden_states,
                router_weight,
            )
            actual = _launch_cutlass_moe_router_dispatch(
                hidden_states,
                router_weight,
            )
            route_weights, route_ids = route_oracle(
                actual.router.router_logits,
            )
            expected_dispatch = _moe_dispatch_reference_unchecked(
                hidden_states,
                actual.router.expert_ids,
                actual.router.router_weights,
                QWEN3_MOE_EXPERTS,
            )
            torch.cuda.synchronize()

            torch.testing.assert_close(
                actual.router.router_logits,
                expected_router.router_logits,
                atol=args.logits_atol,
                rtol=args.logits_rtol,
            )
            if not torch.equal(
                actual.router.expert_ids,
                route_ids.to(torch.int32),
            ):
                raise AssertionError(
                    "Router top-k does not match its CUTLASS logits"
                )
            torch.testing.assert_close(
                actual.router.router_weights,
                route_weights,
                atol=args.atol,
                rtol=args.rtol,
            )
            topk_match = router_topk_match(
                expected_router.expert_ids,
                actual.router.expert_ids,
            )
            if topk_match.set_match_rate < args.min_topk_set_match:
                raise AssertionError(
                    "Router top-k set match below threshold: "
                    f"{topk_match.set_match_rate} < "
                    f"{args.min_topk_set_match}"
                )
            _assert_dispatch_equal(actual.dispatched, expected_dispatch)

            logits_error = tensor_error(
                actual.router.router_logits,
                expected_router.router_logits,
            )
            weights_error = tensor_error(
                actual.router.router_weights,
                route_weights,
            )
            dispatch_hidden_error = tensor_error(
                actual.dispatched.hidden_states,
                expected_dispatch.hidden_states,
            )
            dispatch_weight_error = tensor_error(
                actual.dispatched.router_weights,
                expected_dispatch.router_weights,
            )
            functions = {
                "pytorch": lambda: _pytorch_router_dispatch(
                    hidden_states,
                    router_weight,
                ),
                "router": lambda: _launch_cutlass_moe_router(
                    hidden_states,
                    router_weight,
                ),
                "dispatch": lambda: _launch_cutlass_moe_dispatch(
                    hidden_states,
                    actual.router.expert_ids,
                    actual.router.router_weights,
                ),
                "full": lambda: _launch_cutlass_moe_router_dispatch(
                    hidden_states,
                    router_weight,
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
                        warmup_iters=args.warmup_iters,
                        bench_iters=args.bench_iters,
                        latencies_ms=latencies_ms,
                        logits_error=logits_error,
                        weights_error=weights_error,
                        set_match_rate=topk_match.set_match_rate,
                        order_match_rate=topk_match.order_match_rate,
                        dispatch_hidden_error=dispatch_hidden_error,
                        dispatch_weight_error=dispatch_weight_error,
                        device_name=device_name,
                        torch_version=torch.__version__,
                        cuda_version=torch.version.cuda,
                        git_commit=commit,
                        git_dirty=dirty,
                    )
                )

            del hidden_states, router_weight, expected_router
            del actual, expected_dispatch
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
            "error: CUDA is required for the Router/dispatch benchmark, "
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
