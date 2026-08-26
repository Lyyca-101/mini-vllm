#!/usr/bin/env python
"""Locate accumulated dense-W4A16 differences across Qwen3-MoE layers."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import BenchmarkConfig, make_workload
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.models.qwen3_moe_cutlass import Qwen3MoeCutlassBackend
from nanovllm.models.qwen3_moe_layer import (
    Qwen3MoeDecoderLayer,
    Qwen3MoeLayerStageOutputs,
)
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec
from nanovllm.utils.qwen3_moe_loader import (
    load_qwen3_moe_layer_weights,
    load_qwen3_moe_model_io_from_directory,
)


DEFAULT_MODEL = Path("/opt/models/Qwen3-30B-A3B-GPTQ-Int4")
DEFAULT_CONTINUATION = [220]
DEFAULT_MIN_LOCAL_ROUTE_SET_OVERLAP = 0.999
DEFAULT_MAX_LOCAL_BLOCK_RELATIVE_L2_ERROR = 5e-3
DEFAULT_MAX_FINAL_LOGITS_RELATIVE_L2_ERROR = 8e-2


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare Triton against a selected dense W4A16 backend across "
            "all decoder layers while holding other kernels fixed."
        )
    )
    parser.add_argument("model_dir", type=Path, nargs="?", default=DEFAULT_MODEL)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--num-seqs", type=int, default=4)
    parser.add_argument("--workload-index", type=int, default=3)
    parser.add_argument(
        "--continuation",
        type=int,
        nargs="*",
        default=DEFAULT_CONTINUATION,
    )
    parser.add_argument(
        "--prompt",
        help=(
            "Optional semantic prompt. When omitted, reproduce the synthetic "
            "backend diagnostic workload."
        ),
    )
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--candidate-backend",
        choices=("cutlass", "auto"),
        default="cutlass",
    )
    parser.add_argument(
        "--min-local-route-set-overlap",
        type=float,
        default=DEFAULT_MIN_LOCAL_ROUTE_SET_OVERLAP,
        help=(
            "Minimum selected-expert set overlap across same-input layer "
            "comparisons (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--max-local-block-relative-l2-error",
        type=float,
        default=DEFAULT_MAX_LOCAL_BLOCK_RELATIVE_L2_ERROR,
        help=(
            "Maximum per-layer block-output relative L2 error under the "
            "same input (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--max-final-logits-relative-l2-error",
        type=float,
        default=DEFAULT_MAX_FINAL_LOGITS_RELATIVE_L2_ERROR,
        help=(
            "Maximum last-position logit relative L2 error after full "
            "propagation (default: %(default)s)."
        ),
    )
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def validate_args(args, spec: Qwen3MoeCheckpointSpec | None = None):
    if args.input_len <= 0:
        raise ValueError("--input-len must be positive")
    if args.num_seqs <= 0:
        raise ValueError("--num-seqs must be positive")
    if not 0 <= args.workload_index < args.num_seqs:
        raise ValueError(
            "--workload-index must be in "
            f"[0, {args.num_seqs})"
        )
    if args.device_index < 0:
        raise ValueError("--device-index must be non-negative")
    if args.rtol < 0 or args.atol < 0:
        raise ValueError("--rtol and --atol must be non-negative")
    if not 0 <= args.min_local_route_set_overlap <= 1:
        raise ValueError(
            "--min-local-route-set-overlap must be in [0, 1]"
        )
    if args.max_local_block_relative_l2_error < 0:
        raise ValueError(
            "--max-local-block-relative-l2-error must be non-negative"
        )
    if args.max_final_logits_relative_l2_error < 0:
        raise ValueError(
            "--max-final-logits-relative-l2-error must be non-negative"
        )
    if args.top_k < 2:
        raise ValueError("--top-k must be at least 2")
    if any(token_id < 0 for token_id in args.continuation):
        raise ValueError("--continuation token IDs must be non-negative")
    if spec is not None:
        if args.top_k > spec.vocab_size:
            raise ValueError("--top-k exceeds checkpoint vocabulary size")
        if any(
            token_id >= spec.vocab_size
            for token_id in args.continuation
        ):
            raise ValueError(
                "--continuation contains an out-of-range token ID"
            )


def build_input_ids(args, tokenizer, spec) -> tuple[list[int], str]:
    if args.prompt is not None:
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if isinstance(encoded, Mapping):
            if "input_ids" not in encoded:
                raise ValueError(
                    "chat template result does not contain input_ids"
                )
            encoded = encoded["input_ids"]
        if isinstance(encoded, torch.Tensor):
            prompt_ids = encoded.flatten().tolist()
        else:
            prompt_ids = list(encoded)
            if prompt_ids and isinstance(prompt_ids[0], list):
                if len(prompt_ids) != 1:
                    raise ValueError(
                        "chat template returned more than one sequence"
                    )
                prompt_ids = list(prompt_ids[0])
        if any(not isinstance(token_id, int) for token_id in prompt_ids):
            raise TypeError(
                "chat template input_ids must contain integer token IDs"
            )
        source = "semantic_prompt"
    else:
        special_ids = set(
            getattr(tokenizer, "all_special_ids", []) or []
        )
        workload = make_workload(
            BenchmarkConfig(
                num_seqs=args.num_seqs,
                input_len=args.input_len,
                output_len=max(1, len(args.continuation)),
                seed=args.seed,
            ),
            spec.vocab_size,
            special_ids,
        )
        prompt_ids = workload[args.workload_index][0]
        source = "synthetic_workload"
    return prompt_ids + list(args.continuation), source


def compare_tensors(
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
    expected_norm = torch.linalg.vector_norm(expected)
    difference_norm = torch.linalg.vector_norm(difference)
    result = {
        "shape": list(expected.shape),
        "all_finite": bool(torch.isfinite(actual).all().item()),
        "allclose": bool(
            torch.allclose(actual, expected, rtol=rtol, atol=atol)
        ),
        "max_abs_error": float(absolute.max().item()),
        "mean_abs_error": float(absolute.mean().item()),
        "rmse": float(torch.sqrt(torch.mean(difference.square())).item()),
        "relative_l2_error": (
            float((difference_norm / expected_norm).item())
            if expected_norm.item() != 0
            else None
        ),
    }
    if expected.ndim == 2:
        matches = int(
            (
                expected.argmax(dim=-1)
                == actual.argmax(dim=-1)
            ).sum().item()
        )
        result.update(
            row_argmax_match_count=matches,
            row_count=expected.shape[0],
            row_argmax_match_rate=matches / expected.shape[0],
        )
    return result


def compare_teacher_forced_nll(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> dict[str, Any]:
    if reference_logits.shape != candidate_logits.shape:
        raise ValueError("teacher-forced logit shapes differ")
    if reference_logits.ndim != 2:
        raise ValueError("teacher-forced logits must be rank 2")
    if input_ids.ndim != 1:
        raise ValueError("teacher-forced input IDs must be rank 1")
    if reference_logits.shape[0] != input_ids.numel():
        raise ValueError(
            "teacher-forced logits and input IDs have different lengths"
        )
    if input_ids.numel() < 2:
        raise ValueError(
            "teacher-forced comparison requires at least two tokens"
        )

    targets = input_ids[1:].long()
    reference_nll = F.cross_entropy(
        reference_logits[:-1].float(),
        targets,
        reduction="none",
    )
    candidate_nll = F.cross_entropy(
        candidate_logits[:-1].float(),
        targets,
        reduction="none",
    )
    delta = candidate_nll - reference_nll
    absolute_delta = delta.abs()
    reference_mean = reference_nll.mean()
    candidate_mean = candidate_nll.mean()
    return {
        "target_token_count": targets.numel(),
        "reference_mean_nll": float(reference_mean.item()),
        "candidate_mean_nll": float(candidate_mean.item()),
        "candidate_minus_reference_mean_nll": float(delta.mean().item()),
        "mean_abs_token_nll_delta": float(absolute_delta.mean().item()),
        "max_abs_token_nll_delta": float(absolute_delta.max().item()),
        "reference_perplexity": float(torch.exp(reference_mean).item()),
        "candidate_perplexity": float(torch.exp(candidate_mean).item()),
        "candidate_over_reference_perplexity": float(
            torch.exp(candidate_mean - reference_mean).item()
        ),
        "candidate_lower_nll_token_count": int((delta < 0).sum().item()),
        "equal_nll_token_count": int((delta == 0).sum().item()),
    }


def float_stages(
    outputs: Qwen3MoeLayerStageOutputs,
) -> dict[str, torch.Tensor]:
    return {
        "attention.query": outputs.attention.query,
        "attention.key": outputs.attention.key,
        "attention.value": outputs.attention.value,
        "attention.output": outputs.attention.output,
        "norm.post_attention": outputs.post_attention_normalized,
        "moe.router_logits": outputs.moe.router_logits,
        "moe.output": outputs.moe.output,
        "block.output": outputs.block_output,
    }


def compare_stages(
    reference: Qwen3MoeLayerStageOutputs,
    candidate: Qwen3MoeLayerStageOutputs,
    *,
    rtol: float,
    atol: float,
) -> dict[str, dict[str, Any]]:
    reference_stages = float_stages(reference)
    candidate_stages = float_stages(candidate)
    return {
        name: compare_tensors(
            expected,
            candidate_stages[name],
            rtol=rtol,
            atol=atol,
        )
        for name, expected in reference_stages.items()
    }


def compare_routes(reference, candidate) -> dict[str, Any]:
    reference_ids = reference.expert_ids
    candidate_ids = candidate.expert_ids
    if reference_ids.shape != candidate_ids.shape:
        raise ValueError("expert ID shapes differ")

    element_mismatch = reference_ids != candidate_ids
    row_mismatch = element_mismatch.any(dim=-1)
    reference_sets = torch.sort(reference_ids, dim=-1).values
    candidate_sets = torch.sort(candidate_ids, dim=-1).values
    set_row_mismatch = (reference_sets != candidate_sets).any(dim=-1)
    selected_expert_count = reference_ids.numel()
    overlap_per_token = (
        reference_ids.unsqueeze(-1) == candidate_ids.unsqueeze(-2)
    ).any(dim=-1).sum(dim=-1)
    selected_expert_overlap_count = int(overlap_per_token.sum().item())
    row_mismatch_count = int(row_mismatch.sum().item())
    first_mismatch = None
    if row_mismatch_count:
        token_index = int(
            torch.nonzero(row_mismatch, as_tuple=False)[0, 0].item()
        )
        selected_count = reference_ids.shape[1]
        reference_boundary = topk(
            reference.router_logits[token_index],
            selected_count + 1,
        )
        candidate_boundary = topk(
            candidate.router_logits[token_index],
            selected_count + 1,
        )
        first_mismatch = {
            "token_index": token_index,
            "reference_expert_ids": (
                reference_ids[token_index].tolist()
            ),
            "candidate_expert_ids": (
                candidate_ids[token_index].tolist()
            ),
            "reference_router_weights": (
                reference.router_weights[token_index].float().tolist()
            ),
            "candidate_router_weights": (
                candidate.router_weights[token_index].float().tolist()
            ),
            "reference_topk_plus_one": reference_boundary,
            "candidate_topk_plus_one": candidate_boundary,
            "reference_boundary_margin": (
                reference_boundary["logits"][-2]
                - reference_boundary["logits"][-1]
            ),
            "candidate_boundary_margin": (
                candidate_boundary["logits"][-2]
                - candidate_boundary["logits"][-1]
            ),
        }

    return {
        "all_equal": row_mismatch_count == 0,
        "selected_sets_all_equal": bool(
            not set_row_mismatch.any().item()
        ),
        "element_mismatch_count": int(element_mismatch.sum().item()),
        "token_mismatch_count": row_mismatch_count,
        "selected_set_token_mismatch_count": int(
            set_row_mismatch.sum().item()
        ),
        "selected_set_token_match_rate": float(
            (~set_row_mismatch).float().mean().item()
        ),
        "selected_expert_count": selected_expert_count,
        "selected_expert_overlap_count": selected_expert_overlap_count,
        "selected_expert_overlap_rate": (
            selected_expert_overlap_count / selected_expert_count
        ),
        "minimum_token_selected_expert_overlap_rate": float(
            overlap_per_token.min().item() / reference_ids.shape[1]
        ),
        "token_count": reference_ids.shape[0],
        "first_mismatch": first_mismatch,
    }


def topk(row: torch.Tensor, k: int) -> dict[str, list[Any]]:
    values, indices = torch.topk(row.float(), k=k)
    return {
        "token_ids": indices.tolist(),
        "logits": values.tolist(),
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


def first_layer(
    layers: list[dict[str, Any]],
    predicate,
) -> int | None:
    for layer in layers:
        if predicate(layer):
            return int(layer["layer_index"])
    return None


def summarize(
    layers: list[dict[str, Any]],
    final_logits: dict[str, Any],
) -> dict[str, Any]:
    return {
        "layer_count": len(layers),
        "first_local_block_not_allclose_layer": first_layer(
            layers,
            lambda layer: not layer["local_same_input"]["stages"][
                "block.output"
            ]["allclose"],
        ),
        "first_propagated_block_not_allclose_layer": first_layer(
            layers,
            lambda layer: not layer["propagated"]["block_output"][
                "allclose"
            ],
        ),
        "first_local_router_mismatch_layer": first_layer(
            layers,
            lambda layer: not layer["local_same_input"]["routes"][
                "all_equal"
            ],
        ),
        "first_propagated_router_mismatch_layer": first_layer(
            layers,
            lambda layer: not layer["propagated"]["routes"][
                "all_equal"
            ],
        ),
        "total_local_route_token_mismatches": sum(
            layer["local_same_input"]["routes"][
                "token_mismatch_count"
            ]
            for layer in layers
        ),
        "total_propagated_route_token_mismatches": sum(
            layer["propagated"]["routes"]["token_mismatch_count"]
            for layer in layers
        ),
        "worst_local_route_token_mismatch_count": max(
            layer["local_same_input"]["routes"][
                "token_mismatch_count"
            ]
            for layer in layers
        ),
        "worst_propagated_route_token_mismatch_count": max(
            layer["propagated"]["routes"]["token_mismatch_count"]
            for layer in layers
        ),
        "worst_local_block_max_abs_error": max(
            layer["local_same_input"]["stages"]["block.output"][
                "max_abs_error"
            ]
            for layer in layers
        ),
        "worst_propagated_block_max_abs_error": max(
            layer["propagated"]["block_output"]["max_abs_error"]
            for layer in layers
        ),
        "final_logits_top1_equal": final_logits["top1_equal"],
        "semantic_divergence_detected": (
            not final_logits["top1_equal"]
            or any(
                not layer["propagated"]["routes"]["all_equal"]
                for layer in layers
            )
        ),
    }


def evaluate_correctness_gate(
    layers: list[dict[str, Any]],
    final_logits: dict[str, Any],
    *,
    min_local_route_set_overlap: float,
    max_local_block_relative_l2_error: float,
    max_final_logits_relative_l2_error: float,
) -> dict[str, Any]:
    local_routes = [
        layer["local_same_input"]["routes"] for layer in layers
    ]
    selected_expert_count = sum(
        route["selected_expert_count"] for route in local_routes
    )
    selected_expert_overlap_count = sum(
        route["selected_expert_overlap_count"] for route in local_routes
    )
    route_set_overlap = (
        selected_expert_overlap_count / selected_expert_count
        if selected_expert_count
        else None
    )
    worst_local_block_relative_l2_error = max(
        layer["local_same_input"]["stages"]["block.output"][
            "relative_l2_error"
        ]
        for layer in layers
    )
    final_logits_relative_l2_error = final_logits["last_position"][
        "relative_l2_error"
    ]
    all_finite = all(
        layer["local_same_input"]["stages"]["block.output"][
            "all_finite"
        ]
        for layer in layers
    ) and final_logits["last_position"]["all_finite"]
    criteria = {
        "all_finite": {
            "observed": all_finite,
            "required": True,
            "passed": all_finite,
        },
        "local_route_set_overlap": {
            "observed": route_set_overlap,
            "minimum": min_local_route_set_overlap,
            "passed": (
                route_set_overlap is not None
                and route_set_overlap >= min_local_route_set_overlap
            ),
        },
        "worst_local_block_relative_l2_error": {
            "observed": worst_local_block_relative_l2_error,
            "maximum": max_local_block_relative_l2_error,
            "passed": (
                worst_local_block_relative_l2_error
                <= max_local_block_relative_l2_error
            ),
        },
        "final_logits_relative_l2_error": {
            "observed": final_logits_relative_l2_error,
            "maximum": max_final_logits_relative_l2_error,
            "passed": (
                final_logits_relative_l2_error is not None
                and final_logits_relative_l2_error
                <= max_final_logits_relative_l2_error
            ),
        },
    }
    return {
        "policy": (
            "Gate same-input local route sets and block outputs to isolate "
            "the dense W4A16 backend, then gate propagated last-position "
            "logits. Exact top-1 equality is diagnostic-only."
        ),
        "criteria": criteria,
        "exact_top1_equal_diagnostic": final_logits["top1_equal"],
        "passed": all(criterion["passed"] for criterion in criteria.values()),
    }


def main(argv=None):
    args = parse_args(argv)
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
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_dir,
            local_files_only=True,
        )
        input_token_ids, input_source = build_input_ids(
            args,
            tokenizer,
            spec,
        )
    except (
        FileNotFoundError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("error: CUDA is required for this diagnostic", file=sys.stderr)
        return 2

    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    model_file = args.model_dir / "model.safetensors"
    try:
        loaded_spec, model_io = load_qwen3_moe_model_io_from_directory(
            args.model_dir,
            device,
        )
    except (
        FileNotFoundError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if loaded_spec != spec:
        print("error: checkpoint specs disagree", file=sys.stderr)
        return 2

    input_ids = torch.tensor(
        input_token_ids,
        dtype=torch.int64,
        device=device,
    )
    positions = torch.arange(
        input_ids.numel(),
        dtype=torch.int64,
        device=device,
    )
    hidden_triton = F.embedding(input_ids, model_io.embed_tokens)
    hidden_cutlass = hidden_triton.clone()
    rotary = get_rope(
        spec.head_dim,
        spec.head_dim,
        spec.max_position_embeddings,
        spec.rope_theta,
    ).to(device)
    triton_backend = Qwen3MoeCutlassBackend("triton")
    cutlass_backend = Qwen3MoeCutlassBackend(args.candidate_backend)
    layer_results = []
    started = time.perf_counter()

    try:
        with torch.inference_mode():
            for layer_index in range(spec.num_hidden_layers):
                print(
                    f"diagnosing layer {layer_index}/"
                    f"{spec.num_hidden_layers - 1}",
                    flush=True,
                )
                weights = load_qwen3_moe_layer_weights(
                    model_file,
                    spec,
                    layer_index,
                    device,
                )
                triton_layer = Qwen3MoeDecoderLayer(
                    spec,
                    weights,
                    triton_backend,
                    eps=spec.rms_norm_eps,
                )
                cutlass_layer = Qwen3MoeDecoderLayer(
                    spec,
                    weights,
                    cutlass_backend,
                    eps=spec.rms_norm_eps,
                )
                triton_outputs = triton_layer(
                    hidden_triton,
                    positions,
                    rotary.cos_sin_cache,
                )
                local_outputs = cutlass_layer(
                    hidden_triton,
                    positions,
                    rotary.cos_sin_cache,
                )
                if layer_index == 0:
                    propagated_outputs = local_outputs
                else:
                    propagated_outputs = cutlass_layer(
                        hidden_cutlass,
                        positions,
                        rotary.cos_sin_cache,
                    )

                local_stages = compare_stages(
                    triton_outputs,
                    local_outputs,
                    rtol=args.rtol,
                    atol=args.atol,
                )
                layer_results.append(
                    {
                        "layer_index": layer_index,
                        "local_same_input": {
                            "stages": local_stages,
                            "routes": compare_routes(
                                triton_outputs.moe,
                                local_outputs.moe,
                            ),
                        },
                        "propagated": {
                            "input_hidden_states": compare_tensors(
                                hidden_triton,
                                hidden_cutlass,
                                rtol=args.rtol,
                                atol=args.atol,
                            ),
                            "block_output": compare_tensors(
                                triton_outputs.block_output,
                                propagated_outputs.block_output,
                                rtol=args.rtol,
                                atol=args.atol,
                            ),
                            "routes": compare_routes(
                                triton_outputs.moe,
                                propagated_outputs.moe,
                            ),
                        },
                    }
                )
                hidden_triton = triton_outputs.block_output
                hidden_cutlass = propagated_outputs.block_output
                del (
                    weights,
                    triton_layer,
                    cutlass_layer,
                    triton_outputs,
                    local_outputs,
                    propagated_outputs,
                )
                torch.cuda.empty_cache()

            normalized_triton = triton_backend.rms_norm(
                hidden_triton,
                model_io.final_norm,
                spec.rms_norm_eps,
            )
            normalized_cutlass = cutlass_backend.rms_norm(
                hidden_cutlass,
                model_io.final_norm,
                spec.rms_norm_eps,
            )
            logits_triton = F.linear(
                normalized_triton,
                model_io.lm_head,
            ).float()
            logits_cutlass = F.linear(
                normalized_cutlass,
                model_io.lm_head,
            ).float()
            torch.cuda.synchronize(device)
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    elapsed_ms = (time.perf_counter() - started) * 1000
    last_triton = logits_triton[-1]
    last_cutlass = logits_cutlass[-1]
    triton_topk = topk(last_triton, args.top_k)
    cutlass_topk = topk(last_cutlass, args.top_k)
    final_logits = {
        "all_positions": compare_tensors(
            logits_triton,
            logits_cutlass,
            rtol=args.rtol,
            atol=args.atol,
        ),
        "last_position": compare_tensors(
            last_triton.unsqueeze(0),
            last_cutlass.unsqueeze(0),
            rtol=args.rtol,
            atol=args.atol,
        ),
        "triton_topk": triton_topk,
        "cutlass_topk": cutlass_topk,
        "top1_equal": (
            triton_topk["token_ids"][0]
            == cutlass_topk["token_ids"][0]
        ),
    }
    teacher_forced = compare_teacher_forced_nll(
        logits_triton,
        logits_cutlass,
        input_ids,
    )
    summary = summarize(layer_results, final_logits)
    correctness_gate = evaluate_correctness_gate(
        layer_results,
        final_logits,
        min_local_route_set_overlap=(
            args.min_local_route_set_overlap
        ),
        max_local_block_relative_l2_error=(
            args.max_local_block_relative_l2_error
        ),
        max_final_logits_relative_l2_error=(
            args.max_final_logits_relative_l2_error
        ),
    )
    payload = {
        "schema_version": 2,
        "diagnostic": "qwen3_moe_dense_w4a16_layer_accumulation",
        "model_dir": str(args.model_dir),
        "input_source": input_source,
        "input_token_ids": input_token_ids,
        "prompt_token_count": len(input_token_ids) - len(args.continuation),
        "continuation_token_ids": list(args.continuation),
        "workload_index": (
            args.workload_index if input_source == "synthetic_workload" else None
        ),
        "seed": args.seed,
        "reference_backend": "triton_dense_w4a16",
        "candidate_backend": f"{args.candidate_backend}_dense_w4a16",
        "fixed_attention_core": "pytorch_causal_gqa_prefill",
        "fixed_other_kernels": "cutlass",
        "rtol": args.rtol,
        "atol": args.atol,
        "device_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "git_commit": git_commit(),
        "elapsed_ms_including_layer_loads": elapsed_ms,
        "layers": layer_results,
        "final_logits": final_logits,
        "teacher_forced": teacher_forced,
        "summary": summary,
        "correctness_gate": correctness_gate,
        "diagnostic_complete": True,
        "passed": correctness_gate["passed"],
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    print(serialized)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n", encoding="utf-8")
    return 0 if correctness_gate["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
