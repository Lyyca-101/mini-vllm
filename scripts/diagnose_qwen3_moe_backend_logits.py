#!/usr/bin/env python
"""Isolate Qwen3-MoE backend divergence before token sampling."""

from __future__ import annotations

import argparse
import atexit
import gc
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import BenchmarkConfig, make_workload
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler_output import ModelRunnerOutput
from scripts.compare_qwen3_moe_model_backends import DEFAULT_MODEL


REFERENCE_PROFILE = "flash_triton"
PROFILES = {
    "flash_triton": {
        "decode_attention_backend": "flash",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
        "quant_gemm_backend": "triton",
    },
    "flash_cutlass": {
        "decode_attention_backend": "flash",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
        "quant_gemm_backend": "cutlass",
    },
    "cutlass_triton": {
        "decode_attention_backend": "cutlass",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
        "quant_gemm_backend": "triton",
    },
    "cutlass_cutlass": {
        "decode_attention_backend": "cutlass",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
        "quant_gemm_backend": "cutlass",
    },
}


AXIS_COMPARISONS = {
    "decode_attention_with_triton_gemm": (
        "flash_triton",
        "cutlass_triton",
    ),
    "decode_attention_with_cutlass_gemm": (
        "flash_cutlass",
        "cutlass_cutlass",
    ),
    "quant_gemm_with_flash_attention": (
        "flash_triton",
        "flash_cutlass",
    ),
    "quant_gemm_with_cutlass_attention": (
        "cutlass_triton",
        "cutlass_cutlass",
    ),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare a 2x2 decode-attention x dense-W4A16 backend matrix "
            "under one shared greedy continuation."
        )
    )
    parser.add_argument("model_dir", type=Path, nargs="?", default=DEFAULT_MODEL)
    parser.add_argument("--num-seqs", type=int, default=4)
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def _profile_llm_kwargs(
    args: argparse.Namespace,
    profile: dict[str, str],
) -> dict[str, Any]:
    return {
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_num_seqs": args.num_seqs,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "tensor_parallel_size": 1,
        "enforce_eager": True,
        **profile,
    }


def _make_profile_workload(
    llm: LLM,
    args: argparse.Namespace,
) -> list[tuple[list[int], int]]:
    vocab_size = (
        getattr(llm.tokenizer, "vocab_size", None)
        or llm.model_runner.config.hf_config.vocab_size
    )
    special_ids = set(
        getattr(llm.tokenizer, "all_special_ids", []) or []
    )
    config = BenchmarkConfig(
        num_seqs=args.num_seqs,
        input_len=args.input_len,
        output_len=args.steps,
        seed=args.seed,
    )
    return make_workload(config, int(vocab_size), special_ids)


def _execution_shape(extend_count: int, single_count: int) -> str:
    if extend_count and single_count:
        return "heterogeneous"
    if extend_count:
        return "extend"
    return "single"


def _continuations(
    steps: list[dict[str, Any]],
    num_seqs: int,
) -> list[list[int]]:
    result = [[] for _ in range(num_seqs)]
    for step in steps:
        for workload_index, token_id in zip(
            step["workload_indices"],
            step["selected_tokens"],
        ):
            result[workload_index].append(token_id)
    return result


def run_profile(
    name: str,
    args: argparse.Namespace,
    workload: list[tuple[list[int], int]] | None = None,
    forced_steps: list[list[int]] | None = None,
) -> tuple[
    list[tuple[list[int], int]],
    list[dict[str, Any]],
]:
    print(f"running logits profile: {name}", flush=True)
    llm = None
    try:
        llm = LLM(
            str(args.model_dir),
            **_profile_llm_kwargs(args, PROFILES[name]),
        )
        if workload is None:
            workload = _make_profile_workload(llm, args)

        seq_to_workload = {}
        sampling_params = SamplingParams(
            temperature=1e-5,
            ignore_eos=True,
            max_tokens=args.steps,
        )
        for workload_index, (prompt, _) in enumerate(workload):
            seq_id = llm.add_request(prompt, sampling_params)
            seq_to_workload[seq_id] = workload_index

        steps = []
        step_index = 0
        while not llm.is_finished():
            scheduler_output = llm.scheduler.schedule_unified()
            requests_by_id = {
                request.request_id: request
                for request in scheduler_output.scheduled_requests
            }
            try:
                execution_ids, all_logits = llm.model_runner.call(
                    "run_unified_with_logits",
                    scheduler_output,
                )
                sample_rows = [
                    row
                    for row, request_id in enumerate(execution_ids)
                    if requests_by_id[request_id].needs_sampling
                ]
                sample_request_ids = [
                    execution_ids[row] for row in sample_rows
                ]
                logits = all_logits[sample_rows]
                greedy_tokens = logits.argmax(dim=-1).tolist()
                if forced_steps is None:
                    selected_tokens = greedy_tokens
                else:
                    if step_index >= len(forced_steps):
                        raise ValueError("forced continuation ended early")
                    selected_tokens = forced_steps[step_index]
                    if len(selected_tokens) != len(sample_request_ids):
                        raise ValueError(
                            "forced continuation batch size does not match "
                            f"step {step_index}"
                        )
                workload_indices = [
                    seq_to_workload[request_id]
                    for request_id in sample_request_ids
                ]
                extend_count = sum(
                    request.num_scheduled_tokens > 1
                    for request in scheduler_output.scheduled_requests
                )
                single_count = (
                    len(scheduler_output.scheduled_requests)
                    - extend_count
                )
                steps.append(
                    {
                        "step_index": step_index,
                        "step_id": scheduler_output.step_id,
                        "execution_shape": _execution_shape(
                            extend_count, single_count
                        ),
                        "workload_indices": workload_indices,
                        "greedy_tokens": greedy_tokens,
                        "selected_tokens": list(selected_tokens),
                        "logits": logits,
                    }
                )
                llm.scheduler.commit_step(
                    scheduler_output,
                    ModelRunnerOutput(
                        step_id=scheduler_output.step_id,
                        sampled_token_ids=dict(zip(
                            sample_request_ids, selected_tokens
                        )),
                        executed_request_ids=tuple(
                            request.request_id
                            for request in scheduler_output.scheduled_requests
                        ),
                    ),
                )
            except BaseException:
                if llm.scheduler.has_pending_step(
                    scheduler_output.step_id
                ):
                    llm.scheduler.rollback_step(scheduler_output.step_id)
                raise
            step_index += 1

        if forced_steps is not None and step_index != len(forced_steps):
            raise ValueError("forced continuation has unused steps")
        return workload, steps
    finally:
        if llm is not None:
            try:
                atexit.unregister(llm.exit)
            except Exception:
                pass
            llm.exit()
            del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _topk(row: torch.Tensor, top_k: int) -> dict[str, list]:
    values, indices = torch.topk(row, k=top_k)
    return {
        "token_ids": indices.tolist(),
        "logits": values.tolist(),
    }


def compare_profile_logits(
    reference_steps: list[dict[str, Any]],
    candidate_steps: list[dict[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    if len(reference_steps) != len(candidate_steps):
        raise ValueError("profile step counts differ")

    comparisons = []
    top1_matches = 0
    mean_errors = []
    max_error = 0.0
    first_mismatch = None

    for reference, candidate in zip(reference_steps, candidate_steps):
        if reference["execution_shape"] != candidate["execution_shape"]:
            raise ValueError("profile execution shapes differ")
        if reference["workload_indices"] != candidate["workload_indices"]:
            raise ValueError("profile workload order differs")
        reference_logits = reference["logits"]
        candidate_logits = candidate["logits"]
        if reference_logits.shape != candidate_logits.shape:
            raise ValueError("profile logit shapes differ")

        for row_index, workload_index in enumerate(
            reference["workload_indices"]
        ):
            expected = reference_logits[row_index]
            actual = candidate_logits[row_index]
            error = (actual - expected).abs()
            expected_top = _topk(expected, top_k)
            actual_top = _topk(actual, top_k)
            expected_top1 = expected_top["token_ids"][0]
            actual_top1 = actual_top["token_ids"][0]
            top1_equal = expected_top1 == actual_top1
            top1_matches += int(top1_equal)
            row_max_error = error.max().item()
            row_mean_error = error.mean().item()
            max_error = max(max_error, row_max_error)
            mean_errors.append(row_mean_error)
            forced_token = reference["selected_tokens"][row_index]
            candidate_forced_logit = actual[forced_token].item()
            forced_rank = int(
                (actual > candidate_forced_logit).sum().item() + 1
            )
            record = {
                "step_index": reference["step_index"],
                "execution_shape": reference["execution_shape"],
                "workload_index": workload_index,
                "forced_token": forced_token,
                "reference_top1": expected_top1,
                "candidate_top1": actual_top1,
                "top1_equal": top1_equal,
                "reference_top1_margin": (
                    expected_top["logits"][0]
                    - expected_top["logits"][1]
                ),
                "candidate_top1_margin": (
                    actual_top["logits"][0]
                    - actual_top["logits"][1]
                ),
                "candidate_forced_token_rank": forced_rank,
                "max_abs_error": row_max_error,
                "mean_abs_error": row_mean_error,
                "reference_topk": expected_top,
                "candidate_topk": actual_top,
            }
            comparisons.append(record)
            if not top1_equal and first_mismatch is None:
                first_mismatch = {
                    "step_index": record["step_index"],
                    "execution_shape": record["execution_shape"],
                    "workload_index": workload_index,
                    "reference_top1": expected_top1,
                    "candidate_top1": actual_top1,
                    "reference_top1_margin": (
                        record["reference_top1_margin"]
                    ),
                    "candidate_top1_margin": (
                        record["candidate_top1_margin"]
                    ),
                }

    comparison_count = len(comparisons)
    return {
        "comparison_count": comparison_count,
        "top1_match_count": top1_matches,
        "top1_match_rate": (
            top1_matches / comparison_count if comparison_count else None
        ),
        "all_top1_equal": top1_matches == comparison_count,
        "max_abs_error": max_error,
        "mean_abs_error": (
            sum(mean_errors) / len(mean_errors)
            if mean_errors
            else None
        ),
        "first_top1_mismatch": first_mismatch,
        "comparisons": comparisons,
    }


def main(argv=None):
    args = parse_args(argv)
    if not args.model_dir.is_dir():
        print(
            f"error: model directory not found: {args.model_dir}",
            file=sys.stderr,
        )
        return 2
    if args.num_seqs <= 0 or args.input_len <= 0 or args.steps <= 0:
        print(
            "error: sequence count, input length, and steps must be positive",
            file=sys.stderr,
        )
        return 2
    if args.top_k < 2:
        print("error: --top-k must be at least 2", file=sys.stderr)
        return 2
    if args.max_num_batched_tokens < args.max_model_len:
        print(
            "error: --max-num-batched-tokens must be >= --max-model-len",
            file=sys.stderr,
        )
        return 2

    try:
        workload, reference_steps = run_profile(REFERENCE_PROFILE, args)
        profile_steps = {REFERENCE_PROFILE: reference_steps}
        forced_steps = [
            step["selected_tokens"] for step in reference_steps
        ]
        comparisons = {}
        for profile_name in PROFILES:
            if profile_name == REFERENCE_PROFILE:
                continue
            _, candidate_steps = run_profile(
                profile_name,
                args,
                workload=workload,
                forced_steps=forced_steps,
            )
            profile_steps[profile_name] = candidate_steps
            comparisons[profile_name] = compare_profile_logits(
                reference_steps,
                candidate_steps,
                args.top_k,
            )
        axis_summaries = {}
        for comparison_name, (reference_name, candidate_name) in (
            AXIS_COMPARISONS.items()
        ):
            comparison = compare_profile_logits(
                profile_steps[reference_name],
                profile_steps[candidate_name],
                args.top_k,
            )
            axis_summaries[comparison_name] = {
                "reference_profile": reference_name,
                "candidate_profile": candidate_name,
                **{
                    key: value
                    for key, value in comparison.items()
                    if key != "comparisons"
                },
            }
    except (
        AssertionError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    payload = {
        "schema_version": 2,
        "diagnostic": "qwen3_moe_backend_logits_isolation_matrix",
        "model_dir": str(args.model_dir),
        "seed": args.seed,
        "num_seqs": args.num_seqs,
        "input_len": args.input_len,
        "steps": args.steps,
        "top_k": args.top_k,
        "profile_axes": {
            "decode_attention_backend": ["flash", "cutlass"],
            "quant_gemm_backend": ["triton", "cutlass"],
        },
        "fixed_backends": {
            "kv_cache_write_backend": "cutlass",
            "rms_norm_backend": "cutlass",
            "qk_norm_rope_backend": "cutlass",
        },
        "profiles": PROFILES,
        "reference_profile": REFERENCE_PROFILE,
        "axis_summaries": axis_summaries,
        "shared_continuations": _continuations(
            reference_steps,
            args.num_seqs,
        ),
        "summaries": {
            profile_name: {
                key: value
                for key, value in comparison.items()
                if key != "comparisons"
            }
            for profile_name, comparison in comparisons.items()
        },
        "comparisons": {
            profile_name: comparison["comparisons"]
            for profile_name, comparison in comparisons.items()
        },
        "diagnostic_complete": True,
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    print(serialized)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            serialized + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
