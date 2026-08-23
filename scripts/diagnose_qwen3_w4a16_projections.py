#!/usr/bin/env python
"""Compare real Qwen3-MoE GPTQ projections across W4A16 backends."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernels.quant_gemm import dequantize_gptq_reference
from kernels.quant_gemm.cutlass_loader import w4a16_gptq_cutlass
from kernels.quant_gemm.triton_w4a16 import w4a16_gptq_triton
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec


DEFAULT_MODEL = Path("/opt/models/Qwen3-30B-A3B-GPTQ-Int4")


@dataclass(frozen=True)
class ProjectionCase:
    name: str
    family: str
    projection: str


PROJECTIONS = {
    case.name: case
    for case in (
        ProjectionCase("q_proj", "attention", "q_proj"),
        ProjectionCase("k_proj", "attention", "k_proj"),
        ProjectionCase("v_proj", "attention", "v_proj"),
        ProjectionCase("o_proj", "attention", "o_proj"),
        ProjectionCase("expert_gate", "expert", "gate_proj"),
        ProjectionCase("expert_up", "expert", "up_proj"),
        ProjectionCase("expert_down", "expert", "down_proj"),
    )
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare FP32 dequant-matmul, PyTorch A16 matmul, Triton W4A16, "
            "and CUTLASS W4A16 on real Qwen3-MoE checkpoint projections."
        )
    )
    parser.add_argument("model_dir", type=Path, nargs="?", default=DEFAULT_MODEL)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument(
        "--projection",
        dest="projections",
        nargs="+",
        choices=("all", *PROJECTIONS),
        default=["all"],
    )
    parser.add_argument(
        "--m",
        type=int,
        nargs="+",
        default=[1, 4, 128],
        help="Activation row counts covering decode and prefill.",
    )
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260921)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--list-projections",
        action="store_true",
        help="Print projection names without loading a checkpoint or CUDA.",
    )
    return parser.parse_args(argv)


def selected_projections(names: list[str]) -> list[ProjectionCase]:
    if "all" in names:
        return list(PROJECTIONS.values())
    return [PROJECTIONS[name] for name in names]


def projection_prefix(
    case: ProjectionCase,
    layer_index: int,
    expert_index: int,
) -> str:
    layer = f"model.layers.{layer_index}"
    if case.family == "attention":
        return f"{layer}.self_attn.{case.projection}"
    if case.family == "expert":
        return (
            f"{layer}.mlp.experts.{expert_index}.{case.projection}"
        )
    raise ValueError(f"unknown projection family {case.family!r}")


def validate_args(args, spec: Qwen3MoeCheckpointSpec | None = None):
    if args.layer < 0:
        raise ValueError("--layer must be non-negative")
    if args.expert < 0:
        raise ValueError("--expert must be non-negative")
    if any(M <= 0 for M in args.m):
        raise ValueError(f"all M values must be positive, got {args.m}")
    if args.device_index < 0:
        raise ValueError("--device-index must be non-negative")
    if args.rtol < 0 or args.atol < 0:
        raise ValueError("--rtol and --atol must be non-negative")
    if "all" in args.projections and len(args.projections) != 1:
        raise ValueError("--projection all cannot be combined with other names")
    if spec is not None:
        if args.layer >= spec.num_hidden_layers:
            raise ValueError(
                f"--layer must be less than {spec.num_hidden_layers}"
            )
        if args.expert >= spec.num_experts:
            raise ValueError(
                f"--expert must be less than {spec.num_experts}"
            )


def resolve_tensor_file(model_dir: Path, tensor_name: str) -> Path:
    model_file = model_dir / "model.safetensors"
    if model_file.is_file():
        return model_file

    index_file = model_dir / "model.safetensors.index.json"
    if not index_file.is_file():
        raise FileNotFoundError(
            f"could not find model.safetensors or {index_file}"
        )
    with index_file.open(encoding="utf-8") as file:
        weight_map = json.load(file)["weight_map"]
    try:
        shard_name = weight_map[tensor_name]
    except KeyError as error:
        raise KeyError(f"tensor not found in index: {tensor_name}") from error
    tensor_file = model_dir / shard_name
    if not tensor_file.is_file():
        raise FileNotFoundError(f"checkpoint shard not found: {tensor_file}")
    return tensor_file


def load_projection(
    model_dir: Path,
    prefix: str,
    device: torch.device,
) -> tuple[Path, tuple[torch.Tensor, ...]]:
    names = {
        suffix: f"{prefix}.{suffix}"
        for suffix in ("qweight", "qzeros", "scales", "g_idx")
    }
    files = {
        suffix: resolve_tensor_file(model_dir, name)
        for suffix, name in names.items()
    }
    if len(set(files.values())) != 1:
        raise ValueError(
            f"projection tensors span multiple shards: {prefix}"
        )

    tensor_file = next(iter(files.values()))
    with safe_open(str(tensor_file), framework="pt", device="cpu") as tensors:
        loaded = tuple(
            tensors.get_tensor(names[suffix])
            .to(device=device)
            .contiguous()
            for suffix in ("qweight", "qzeros", "scales", "g_idx")
        )
    return tensor_file, loaded


def comparison_metrics(
    expected: torch.Tensor,
    actual: torch.Tensor,
    *,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    if expected.shape != actual.shape:
        raise ValueError(
            f"comparison shape mismatch: {expected.shape} != {actual.shape}"
        )
    expected = expected.float()
    actual = actual.float()
    difference = actual - expected
    absolute = difference.abs()
    tolerance = atol + rtol * expected.abs()
    expected_norm = torch.linalg.vector_norm(expected)
    difference_norm = torch.linalg.vector_norm(difference)
    rows = expected.shape[0]
    argmax_matches = int(
        (expected.argmax(dim=-1) == actual.argmax(dim=-1)).sum().item()
    )
    return {
        "all_finite": bool(torch.isfinite(actual).all().item()),
        "allclose": bool(torch.all(absolute <= tolerance).item()),
        "max_abs_error": float(absolute.max().item()),
        "mean_abs_error": float(absolute.mean().item()),
        "p99_abs_error": float(torch.quantile(absolute, 0.99).item()),
        "rmse": float(torch.sqrt(torch.mean(difference.square())).item()),
        "relative_l2_error": (
            float((difference_norm / expected_norm).item())
            if expected_norm.item() != 0
            else None
        ),
        "within_tolerance_fraction": float(
            (absolute <= tolerance).float().mean().item()
        ),
        "exact_element_match_fraction": float(
            (expected == actual).float().mean().item()
        ),
        "row_argmax_match_count": argmax_matches,
        "row_count": rows,
        "row_argmax_match_rate": argmax_matches / rows,
    }


def output_stats(output: torch.Tensor) -> dict[str, Any]:
    output = output.float()
    return {
        "all_finite": bool(torch.isfinite(output).all().item()),
        "min": float(output.min().item()),
        "max": float(output.max().item()),
        "mean": float(output.mean().item()),
        "rms": float(torch.sqrt(torch.mean(output.square())).item()),
    }


def run_projection_case(
    *,
    case: ProjectionCase,
    prefix: str,
    tensor_file: Path,
    weights: tuple[torch.Tensor, ...],
    M: int,
    device: torch.device,
    seed: int,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    qweight, qzeros, scales, g_idx = weights
    K = g_idx.numel()
    N = scales.shape[1]
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    x = torch.randn(
        (M, K),
        dtype=torch.float16,
        device=device,
        generator=generator,
    )

    weight_fp32 = dequantize_gptq_reference(
        qweight,
        qzeros,
        scales,
        g_idx,
    )
    weight_fp16 = weight_fp32.to(torch.float16)
    reference_fp32 = x.float() @ weight_fp32
    torch_a16 = (x @ weight_fp16).float()
    triton = w4a16_gptq_triton(x, qweight, qzeros, scales, g_idx)
    cutlass = w4a16_gptq_cutlass(x, qweight, qzeros, scales, g_idx)
    torch.cuda.synchronize(device)

    outputs = {
        "reference_fp32": reference_fp32,
        "torch_a16": torch_a16,
        "triton": triton,
        "cutlass": cutlass,
    }
    comparisons = {
        "torch_a16_vs_fp32": comparison_metrics(
            reference_fp32, torch_a16, rtol=rtol, atol=atol
        ),
        "triton_vs_fp32": comparison_metrics(
            reference_fp32, triton, rtol=rtol, atol=atol
        ),
        "cutlass_vs_fp32": comparison_metrics(
            reference_fp32, cutlass, rtol=rtol, atol=atol
        ),
        "triton_vs_torch_a16": comparison_metrics(
            torch_a16, triton, rtol=rtol, atol=atol
        ),
        "cutlass_vs_torch_a16": comparison_metrics(
            torch_a16, cutlass, rtol=rtol, atol=atol
        ),
        "cutlass_vs_triton": comparison_metrics(
            triton, cutlass, rtol=rtol, atol=atol
        ),
    }

    model_outputs = {
        name: output.to(torch.float16).float()
        for name, output in outputs.items()
    }
    model_cast_comparisons = {
        "cutlass_vs_triton": comparison_metrics(
            model_outputs["triton"],
            model_outputs["cutlass"],
            rtol=rtol,
            atol=atol,
        ),
        "cutlass_vs_torch_a16": comparison_metrics(
            model_outputs["torch_a16"],
            model_outputs["cutlass"],
            rtol=rtol,
            atol=atol,
        ),
        "triton_vs_torch_a16": comparison_metrics(
            model_outputs["torch_a16"],
            model_outputs["triton"],
            rtol=rtol,
            atol=atol,
        ),
    }

    return {
        "case_name": case.name,
        "family": case.family,
        "tensor_prefix": prefix,
        "tensor_file": str(tensor_file),
        "shape": {"M": M, "K": K, "N": N},
        "activation": output_stats(x),
        "outputs": {
            name: output_stats(output)
            for name, output in outputs.items()
        },
        "comparisons_fp32_output": comparisons,
        "comparisons_after_model_fp16_cast": model_cast_comparisons,
        "cutlass_contract_passed": comparisons["cutlass_vs_fp32"][
            "allclose"
        ],
    }


def git_commit() -> str:
    completed = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return (
        completed.stdout.strip()
        if completed.returncode == 0
        else "unknown"
    )


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    cutlass_contract_failures = [
        {
            "case_name": result["case_name"],
            "shape": result["shape"],
        }
        for result in results
        if not result["cutlass_contract_passed"]
    ]
    pairwise = [
        result["comparisons_fp32_output"]["cutlass_vs_triton"]
        for result in results
    ]
    return {
        "case_count": len(results),
        "cutlass_contract_failure_count": len(cutlass_contract_failures),
        "cutlass_contract_failures": cutlass_contract_failures,
        "cutlass_contract_all_passed": not cutlass_contract_failures,
        "cutlass_vs_triton_worst_max_abs_error": max(
            metric["max_abs_error"] for metric in pairwise
        ),
        "cutlass_vs_triton_worst_relative_l2_error": max(
            metric["relative_l2_error"] for metric in pairwise
            if metric["relative_l2_error"] is not None
        ),
        "cutlass_vs_triton_row_argmax_mismatch_count": sum(
            metric["row_count"] - metric["row_argmax_match_count"]
            for metric in pairwise
        ),
        "cutlass_vs_triton_row_count": sum(
            metric["row_count"] for metric in pairwise
        ),
    }


def main(argv=None):
    args = parse_args(argv)
    if args.list_projections:
        print(json.dumps(list(PROJECTIONS), indent=2))
        return 0
    if not args.model_dir.is_dir():
        print(
            f"error: model directory not found: {args.model_dir}",
            file=sys.stderr,
        )
        return 2

    try:
        validate_args(args)
        spec = Qwen3MoeCheckpointSpec.from_json(
            args.model_dir / "config.json"
        )
        spec.validate_supported_layout()
        validate_args(args, spec)
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("error: CUDA is required for this diagnostic", file=sys.stderr)
        return 2

    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    results = []
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.inference_mode():
            for case_index, case in enumerate(
                selected_projections(args.projections)
            ):
                prefix = projection_prefix(
                    case,
                    args.layer,
                    args.expert,
                )
                print(f"loading projection: {prefix}", flush=True)
                tensor_file, weights = load_projection(
                    args.model_dir,
                    prefix,
                    device,
                )
                for M in args.m:
                    print(
                        f"running {case.name}: M={M}",
                        flush=True,
                    )
                    results.append(
                        run_projection_case(
                            case=case,
                            prefix=prefix,
                            tensor_file=tensor_file,
                            weights=weights,
                            M=M,
                            device=device,
                            seed=args.seed + case_index * 1000 + M,
                            rtol=args.rtol,
                            atol=args.atol,
                        )
                    )
                del weights
                torch.cuda.empty_cache()
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32

    summary = summarize(results)
    payload = {
        "schema_version": 1,
        "diagnostic": "qwen3_moe_real_projection_w4a16",
        "model_dir": str(args.model_dir),
        "layer_index": args.layer,
        "expert_index": args.expert,
        "activation_dtype": "float16",
        "m_values": args.m,
        "rtol": args.rtol,
        "atol": args.atol,
        "seed": args.seed,
        "device_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "git_commit": git_commit(),
        "tf32_allowed_for_fp32_reference": False,
        "summary": summary,
        "results": results,
        "diagnostic_complete": True,
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    print(serialized)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n", encoding="utf-8")
    return 0 if summary["cutlass_contract_all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
