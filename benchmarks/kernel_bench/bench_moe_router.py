"""Benchmark PyTorch and CUTLASS Qwen3-MoE FP16 Router phases."""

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
from kernels.moe import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_TOP_K,
    moe_router_reference,
    router_topk_match,
)
from kernels.moe.cutlass_moe_router_loader import (
    _launch_cutlass_moe_router,
    _launch_cutlass_moe_router_gemm,
    _launch_cutlass_moe_router_topk,
)

DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
ROUTER_WEIGHT_STD = 0.0625
PHASE_KERNEL_NAMES = {
    "pytorch": "pytorch_qwen3_moe_router_reference",
    "cutlass_gemm": "cutlass_qwen3_moe_router_gemm_v1",
    "cutlass_topk": "cuda_qwen3_moe_router_softmax_topk_v1",
    "cutlass_full": "cutlass_qwen3_moe_router_v1",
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
class RouterCase:
    num_tokens: int
    dtype_name: str

    @property
    def name(self) -> str:
        return f"t{self.num_tokens}_{self.dtype_name}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Qwen3-MoE PyTorch Router and CUTLASS V1 phases."
        )
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 4, 16, 128, 512, 2048, 4096],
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
        default=["pytorch"],
    )
    parser.add_argument("--warmup-iters", type=int, default=20)
    parser.add_argument("--bench-iters", type=int, default=100)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--logits-atol", type=float, default=1e-2)
    parser.add_argument("--logits-rtol", type=float, default=2e-3)
    parser.add_argument(
        "--min-topk-set-match",
        type=float,
        default=0.99,
        help=(
            "Minimum end-to-end CUTLASS/PyTorch expert-set agreement. "
            "The routing stage itself must match its logits exactly."
        ),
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
    if any(
        dtype_name != "float16"
        for dtype_name in args.dtypes
    ) and any(
        phase.startswith("cutlass_") for phase in args.phases
    ):
        raise ValueError("CUTLASS Router phases require --dtype float16")


def selected_cases(args):
    return [
        RouterCase(num_tokens, dtype_name)
        for num_tokens in args.tokens
        for dtype_name in args.dtypes
    ]


def case_manifest(args):
    return [
        {
            "case_name": case.name,
            "num_tokens": case.num_tokens,
            "hidden_size": QWEN3_MOE_HIDDEN_SIZE,
            "num_experts": QWEN3_MOE_EXPERTS,
            "top_k": QWEN3_MOE_TOP_K,
            "dtype": case.dtype_name,
            "normalize_topk": True,
            "synthetic_router_weight_std": ROUTER_WEIGHT_STD,
        }
        for case in selected_cases(args)
    ]


def argsort_router_oracle(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
):
    logits = torch.nn.functional.linear(hidden_states, router_weight)
    return route_oracle(logits, include_logits=True)


def route_oracle(
    logits: torch.Tensor,
    *,
    include_logits: bool = False,
):
    probabilities = torch.softmax(logits, dtype=torch.float32, dim=-1)
    expert_ids = torch.argsort(
        probabilities,
        dim=-1,
        descending=True,
        stable=True,
    )[:, :QWEN3_MOE_TOP_K]
    router_weights = probabilities.gather(1, expert_ids)
    router_weights /= router_weights.sum(dim=-1, keepdim=True)
    output = (router_weights.to(logits.dtype), expert_ids)
    return (logits, *output) if include_logits else output


def tensor_error(actual: torch.Tensor, expected: torch.Tensor):
    error = (actual.float() - expected.float()).abs()
    return error.max().item(), error.mean().item()


def build_result(
    *,
    case,
    warmup_iters,
    bench_iters,
    latencies_ms,
    max_abs_error,
    mean_abs_error,
    set_match_rate,
    order_match_rate,
    device_name,
    torch_version,
    cuda_version,
    git_commit,
    git_dirty,
    phase="pytorch",
    logits_max_abs_error=0.0,
    logits_mean_abs_error=0.0,
    route_stage_set_match_rate=1.0,
):
    latency_avg_ms = math.fsum(latencies_ms) / len(latencies_ms)
    router_gemm_flops = (
        2.0
        * case.num_tokens
        * QWEN3_MOE_HIDDEN_SIZE
        * QWEN3_MOE_EXPERTS
    )
    has_gemm = phase != "cutlass_topk"
    result = {
        "kernel_name": PHASE_KERNEL_NAMES[phase],
        "case_name": case.name,
        "dtype": case.dtype_name,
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
            if has_gemm
            else None
        ),
        "device_name": device_name,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "implementation": (
            "pytorch" if phase == "pytorch" else "cutlass_cuda"
        ),
        "phase": {
            "pytorch": "full",
            "cutlass_gemm": "gemm",
            "cutlass_topk": "softmax_topk",
            "cutlass_full": "full",
        }[phase],
        "reference": "stable_argsort_router_oracle",
        "logits_max_abs_error": logits_max_abs_error,
        "logits_mean_abs_error": logits_mean_abs_error,
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "topk_set_match_rate": set_match_rate,
        "topk_order_match_rate": order_match_rate,
        "route_stage_set_match_rate": route_stage_set_match_rate,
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
    needs_cutlass = any(
        phase.startswith("cutlass_") for phase in args.phases
    )

    with torch.inference_mode():
        for case_index, case in enumerate(selected_cases(args)):
            dtype = DTYPES[case.dtype_name]
            generator = torch.Generator(device=device)
            generator.manual_seed(args.seed + case_index)
            hidden_states = torch.randn(
                (case.num_tokens, QWEN3_MOE_HIDDEN_SIZE),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            router_weight = torch.randn(
                (QWEN3_MOE_EXPERTS, QWEN3_MOE_HIDDEN_SIZE),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            router_weight.mul_(ROUTER_WEIGHT_STD)

            expected_logits, expected_weights, expected_ids = (
                argsort_router_oracle(hidden_states, router_weight)
            )
            pytorch_output = moe_router_reference(
                hidden_states,
                router_weight,
            )
            torch.testing.assert_close(
                pytorch_output.router_logits,
                expected_logits,
                atol=0,
                rtol=0,
            )
            pytorch_match = router_topk_match(
                expected_ids,
                pytorch_output.expert_ids,
            )
            pytorch_logits_error = tensor_error(
                pytorch_output.router_logits,
                expected_logits,
            )
            pytorch_weights_error = tensor_error(
                pytorch_output.router_weights,
                expected_weights,
            )

            cutlass_output = None
            cutlass_metrics = None
            if needs_cutlass:
                cutlass_output = _launch_cutlass_moe_router(
                    hidden_states,
                    router_weight,
                )
                route_weights, route_ids = route_oracle(
                    cutlass_output.router_logits
                )
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    cutlass_output.router_logits,
                    expected_logits,
                    atol=args.logits_atol,
                    rtol=args.logits_rtol,
                )
                if not torch.equal(
                    cutlass_output.expert_ids,
                    route_ids.to(torch.int32),
                ):
                    raise AssertionError(
                        "CUDA softmax/top-k does not match the stable "
                        "route oracle for its CUTLASS logits"
                    )
                torch.testing.assert_close(
                    cutlass_output.router_weights,
                    route_weights,
                    atol=args.atol,
                    rtol=args.rtol,
                )
                cutlass_match = router_topk_match(
                    expected_ids,
                    cutlass_output.expert_ids,
                )
                if (
                    cutlass_match.set_match_rate
                    < args.min_topk_set_match
                ):
                    raise AssertionError(
                        "end-to-end Router top-k set match below "
                        f"threshold: {cutlass_match.set_match_rate} < "
                        f"{args.min_topk_set_match}"
                    )
                cutlass_metrics = {
                    "logits_error": tensor_error(
                        cutlass_output.router_logits,
                        expected_logits,
                    ),
                    "weights_error": tensor_error(
                        cutlass_output.router_weights,
                        route_weights,
                    ),
                    "match": cutlass_match,
                }

            for phase in args.phases:
                if phase == "pytorch":
                    function = lambda: moe_router_reference(
                        hidden_states,
                        router_weight,
                    )
                    logits_error = pytorch_logits_error
                    weights_error = pytorch_weights_error
                    match = pytorch_match
                elif phase == "cutlass_gemm":
                    function = lambda: _launch_cutlass_moe_router_gemm(
                        hidden_states,
                        router_weight,
                    )
                    logits_error = cutlass_metrics["logits_error"]
                    weights_error = cutlass_metrics["weights_error"]
                    match = cutlass_metrics["match"]
                elif phase == "cutlass_topk":
                    function = lambda: _launch_cutlass_moe_router_topk(
                        cutlass_output.router_logits
                    )
                    logits_error = cutlass_metrics["logits_error"]
                    weights_error = cutlass_metrics["weights_error"]
                    match = cutlass_metrics["match"]
                else:
                    function = lambda: _launch_cutlass_moe_router(
                        hidden_states,
                        router_weight,
                    )
                    logits_error = cutlass_metrics["logits_error"]
                    weights_error = cutlass_metrics["weights_error"]
                    match = cutlass_metrics["match"]

                latencies_ms = measure_cuda(
                    function,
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
                        logits_max_abs_error=logits_error[0],
                        logits_mean_abs_error=logits_error[1],
                        max_abs_error=weights_error[0],
                        mean_abs_error=weights_error[1],
                        set_match_rate=match.set_match_rate,
                        order_match_rate=match.order_match_rate,
                        route_stage_set_match_rate=1.0,
                        device_name=device_name,
                        torch_version=torch.__version__,
                        cuda_version=torch.version.cuda,
                        git_commit=commit,
                        git_dirty=dirty,
                    )
                )

            del hidden_states, router_weight
            del expected_logits, expected_weights, expected_ids
            del pytorch_output
            if cutlass_output is not None:
                del cutlass_output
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
            "error: CUDA is required for the Router benchmark, "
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
