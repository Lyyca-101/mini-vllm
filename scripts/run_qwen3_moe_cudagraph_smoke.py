#!/usr/bin/env python
"""Validate Qwen3-MoE decode graphs and heterogeneous split execution.

The split comparison keeps one extend request alongside running decodes.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from nanovllm import LLM
from scripts.run_qwen3_moe_minivllm_smoke import (
    DEFAULT_CASES,
    _encode_cases,
    _make_scheduled_request,
    _make_scheduler_output,
)


DEFAULT_BATCH_SIZES = (1, 2, 4)
CAPTURED_SMALL_BATCH_SIZES = (1, 2, 4, 8)
PREFIX_TOKENS = 7
NUM_INPUT_VARIANTS = 2


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare Qwen3-MoE pure-decode CUDA Graph replay and "
            "heterogeneous extend-eager/decode-graph split execution "
            "against their single-forward eager references."
        )
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        choices=CAPTURED_SMALL_BATCH_SIZES,
        default=list(DEFAULT_BATCH_SIZES),
    )
    parser.add_argument("--max-model-len", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument(
        "--quant-gemm-backend",
        choices=("triton", "cutlass", "grouped", "auto"),
        default="cutlass",
    )
    parser.add_argument("--logits-atol", type=float, default=1e-3)
    parser.add_argument("--logits-rtol", type=float, default=1e-4)
    parser.add_argument("--split-extend-tokens", type=int, default=3)
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args(argv)


def _validate_args(args) -> None:
    if args.max_model_len <= PREFIX_TOKENS:
        raise ValueError(
            f"--max-model-len must exceed {PREFIX_TOKENS}"
        )
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("--gpu-memory-utilization must be in (0, 1]")
    if args.logits_atol < 0 or args.logits_rtol < 0:
        raise ValueError("logits tolerances must be non-negative")
    if args.split_extend_tokens < 2:
        raise ValueError("--split-extend-tokens must be at least 2")
    if args.split_extend_tokens > args.max_model_len:
        raise ValueError("--split-extend-tokens exceeds --max-model-len")
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        raise ValueError("--batch-sizes must not contain duplicates")


def _prompt_tokens(tokenizer, batch_size: int) -> list[list[int]]:
    encoded = _encode_cases(tokenizer, thinking=False)
    prompts = []
    required = PREFIX_TOKENS + 1
    for index in range(batch_size):
        tokens = encoded[index % len(DEFAULT_CASES)]
        if len(tokens) < required:
            raise RuntimeError(
                f"prompt {index} has {len(tokens)} tokens; need {required}"
            )
        prompts.append(tokens[:required])
    return prompts


def _restore_blocks(runner, block_indices, snapshot) -> None:
    runner.kv_cache.index_copy_(2, block_indices, snapshot)


def _new_token_kv(runner, block_indices) -> torch.Tensor:
    return runner.kv_cache.index_select(2, block_indices)[
        :, :, :, PREFIX_TOKENS
    ].clone()


def _execution_record(runner) -> dict:
    plan = runner.last_execution_plan
    metrics = runner.last_execution_metrics
    if plan is None or metrics is None:
        raise RuntimeError("model runner did not report an execution plan")
    return {
        "execution_mode": plan.execution_mode,
        "decision_reason": plan.decision_reason,
        "graph_batch_size": plan.graph_batch_size,
        "model_forward_count": metrics.model_forward_count,
        "graph_replay_decode_tokens": (
            metrics.graph_replay_decode_tokens
        ),
        "eager_decode_tokens": metrics.eager_decode_tokens,
        "eager_extend_tokens": metrics.eager_extend_tokens,
        "fallback_reason": metrics.fallback_reason,
    }


def _decode_requests(
    prompts: list[list[int]],
    block_ids: list[int],
    request_id_base: int,
    variant: int,
    vocab_size: int,
):
    requests = []
    for index, (base_tokens, block_id) in enumerate(
        zip(prompts, block_ids)
    ):
        tokens = list(base_tokens)
        tokens[-1] = (tokens[-1] + variant) % vocab_size
        requests.append(
            _make_scheduled_request(
                request_id_base + index,
                tokens,
                PREFIX_TOKENS,
                1,
                block_id,
                True,
            )
        )
    return tuple(requests)


def _run_batch_case(
    runner,
    tokenizer,
    batch_size: int,
    logits_atol: float,
    logits_rtol: float,
) -> list[dict]:
    prompts = _prompt_tokens(tokenizer, batch_size)
    num_blocks = runner.kv_cache.size(2)
    if num_blocks < batch_size:
        raise RuntimeError(
            f"need {batch_size} KV blocks, runner has {num_blocks}"
        )
    block_ids = list(range(num_blocks - batch_size, num_blocks))
    block_indices = torch.tensor(
        block_ids,
        dtype=torch.int64,
        device=runner.kv_cache.device,
    )
    request_id_base = batch_size * 10_000
    prime_requests = tuple(
        _make_scheduled_request(
            request_id_base + index,
            tokens,
            0,
            PREFIX_TOKENS,
            block_id,
            False,
        )
        for index, (tokens, block_id) in enumerate(
            zip(prompts, block_ids)
        )
    )
    runner.enforce_eager = False
    runner.run_with_logits(
        _make_scheduler_output(request_id_base, prime_requests)
    )
    prefix_snapshot = runner.kv_cache.index_select(
        2, block_indices
    ).clone()

    records = []
    vocab_size = runner.config.hf_config.vocab_size
    for variant in range(NUM_INPUT_VARIANTS):
        requests = _decode_requests(
            prompts,
            block_ids,
            request_id_base,
            variant,
            vocab_size,
        )
        scheduler_output = _make_scheduler_output(
            request_id_base + variant + 1,
            requests,
        )

        _restore_blocks(runner, block_indices, prefix_snapshot)
        runner.enforce_eager = True
        eager_ids, eager_logits = runner.run_with_logits(scheduler_output)
        torch.cuda.synchronize()
        eager_kv = _new_token_kv(runner, block_indices)
        eager_execution = _execution_record(runner)

        _restore_blocks(runner, block_indices, prefix_snapshot)
        runner.enforce_eager = False
        graph_ids, graph_logits = runner.run_with_logits(scheduler_output)
        torch.cuda.synchronize()
        graph_kv = _new_token_kv(runner, block_indices)
        graph_execution = _execution_record(runner)

        logits_error = (graph_logits - eager_logits).abs()
        kv_error = (graph_kv.float() - eager_kv.float()).abs()
        logits_close = torch.allclose(
            graph_logits,
            eager_logits,
            atol=logits_atol,
            rtol=logits_rtol,
        )
        kv_exact = torch.equal(graph_kv, eager_kv)
        top1_match = torch.equal(
            graph_logits.argmax(dim=-1),
            eager_logits.argmax(dim=-1),
        )
        routing_valid = (
            eager_execution["decision_reason"] == "eager_enforced"
            and eager_execution["eager_decode_tokens"] == batch_size
            and graph_execution["decision_reason"] == "decode_graph"
            and graph_execution["graph_batch_size"] == batch_size
            and graph_execution["graph_replay_decode_tokens"] == batch_size
            and graph_execution["model_forward_count"] == 1
        )
        records.append({
            "batch_size": batch_size,
            "input_variant": variant,
            "request_ids_match": eager_ids == graph_ids,
            "logits_max_abs_error": float(logits_error.max().item()),
            "logits_mean_abs_error": float(logits_error.mean().item()),
            "kv_max_abs_error": float(kv_error.max().item()),
            "kv_mean_abs_error": float(kv_error.mean().item()),
            "logits_close": bool(logits_close),
            "kv_exact": bool(kv_exact),
            "top1_match": bool(top1_match),
            "eager_execution": eager_execution,
            "graph_execution": graph_execution,
            "routing_valid": bool(routing_valid),
            "passed": bool(
                eager_ids == graph_ids
                and logits_close
                and kv_exact
                and top1_match
                and routing_valid
            ),
        })
    return records


def _split_kv_outputs(
    runner,
    decode_block_indices: torch.Tensor,
    extend_block_id: int,
    extend_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    decode_kv = runner.kv_cache.index_select(
        2, decode_block_indices
    )[:, :, :, PREFIX_TOKENS].clone()
    extend_kv = runner.kv_cache[
        :, :, extend_block_id, :extend_tokens
    ].clone()
    return decode_kv, extend_kv


def _run_split_case(
    runner,
    tokenizer,
    batch_size: int,
    extend_tokens: int,
    logits_atol: float,
    logits_rtol: float,
) -> list[dict]:
    prompts = _prompt_tokens(tokenizer, batch_size + 1)
    num_blocks = runner.kv_cache.size(2)
    required_blocks = batch_size + 1
    if num_blocks < required_blocks:
        raise RuntimeError(
            f"need {required_blocks} KV blocks, runner has {num_blocks}"
        )
    block_ids = list(range(num_blocks - required_blocks, num_blocks))
    decode_block_ids = block_ids[:batch_size]
    extend_block_id = block_ids[-1]
    all_block_indices = torch.tensor(
        block_ids,
        dtype=torch.int64,
        device=runner.kv_cache.device,
    )
    decode_block_indices = all_block_indices[:batch_size]
    request_id_base = 100_000 + batch_size * 10_000

    prime_requests = tuple(
        _make_scheduled_request(
            request_id_base + index,
            tokens,
            0,
            PREFIX_TOKENS,
            block_id,
            False,
        )
        for index, (tokens, block_id) in enumerate(
            zip(prompts[:batch_size], decode_block_ids)
        )
    )
    runner.enforce_eager = False
    runner.execution_policy = "single_forward"
    runner.run_with_logits(
        _make_scheduler_output(request_id_base, prime_requests)
    )
    block_snapshot = runner.kv_cache.index_select(
        2, all_block_indices
    ).clone()

    records = []
    vocab_size = runner.config.hf_config.vocab_size
    for variant in range(NUM_INPUT_VARIANTS):
        decode_requests = _decode_requests(
            prompts[:batch_size],
            decode_block_ids,
            request_id_base,
            variant,
            vocab_size,
        )
        extend_token_ids = list(prompts[-1][:extend_tokens])
        extend_token_ids[-1] = (
            extend_token_ids[-1] + variant
        ) % vocab_size
        extend_request = _make_scheduled_request(
            request_id_base + batch_size,
            extend_token_ids,
            0,
            extend_tokens,
            extend_block_id,
            True,
        )
        requests = decode_requests + (extend_request,)
        scheduler_output = _make_scheduler_output(
            request_id_base + variant + 1,
            requests,
        )

        _restore_blocks(runner, all_block_indices, block_snapshot)
        runner.execution_policy = "single_forward"
        eager_ids, eager_logits = runner.run_with_logits(scheduler_output)
        torch.cuda.synchronize()
        eager_decode_kv, eager_extend_kv = _split_kv_outputs(
            runner,
            decode_block_indices,
            extend_block_id,
            extend_tokens,
        )
        eager_execution = _execution_record(runner)

        _restore_blocks(runner, all_block_indices, block_snapshot)
        runner.execution_policy = "split_graph_eager"
        split_ids, split_logits = runner.run_with_logits(scheduler_output)
        torch.cuda.synchronize()
        split_decode_kv, split_extend_kv = _split_kv_outputs(
            runner,
            decode_block_indices,
            extend_block_id,
            extend_tokens,
        )
        split_execution = _execution_record(runner)

        logits_error = (split_logits - eager_logits).abs()
        decode_kv_error = (
            split_decode_kv.float() - eager_decode_kv.float()
        ).abs()
        extend_kv_error = (
            split_extend_kv.float() - eager_extend_kv.float()
        ).abs()
        logits_close = torch.allclose(
            split_logits,
            eager_logits,
            atol=logits_atol,
            rtol=logits_rtol,
        )
        decode_kv_close = torch.allclose(
            split_decode_kv,
            eager_decode_kv,
            atol=logits_atol,
            rtol=logits_rtol,
        )
        extend_kv_close = torch.allclose(
            split_extend_kv,
            eager_extend_kv,
            atol=logits_atol,
            rtol=logits_rtol,
        )
        top1_match = torch.equal(
            split_logits.argmax(dim=-1),
            eager_logits.argmax(dim=-1),
        )
        routing_valid = (
            eager_execution["decision_reason"] == "eager_extend"
            and eager_execution["model_forward_count"] == 1
            and eager_execution["eager_decode_tokens"] == batch_size
            and eager_execution["eager_extend_tokens"] == extend_tokens
            and split_execution["decision_reason"]
            == "split_graph_eager"
            and split_execution["graph_batch_size"] == batch_size
            and split_execution["model_forward_count"] == 2
            and split_execution["graph_replay_decode_tokens"]
            == batch_size
            and split_execution["eager_decode_tokens"] == 0
            and split_execution["eager_extend_tokens"] == extend_tokens
            and split_execution["fallback_reason"] is None
        )
        records.append({
            "decode_batch_size": batch_size,
            "extend_tokens": extend_tokens,
            "input_variant": variant,
            "request_ids_match": eager_ids == split_ids,
            "logits_max_abs_error": float(logits_error.max().item()),
            "logits_mean_abs_error": float(logits_error.mean().item()),
            "decode_kv_max_abs_error": float(
                decode_kv_error.max().item()
            ),
            "decode_kv_mean_abs_error": float(
                decode_kv_error.mean().item()
            ),
            "extend_kv_max_abs_error": float(
                extend_kv_error.max().item()
            ),
            "extend_kv_mean_abs_error": float(
                extend_kv_error.mean().item()
            ),
            "logits_close": bool(logits_close),
            "decode_kv_close": bool(decode_kv_close),
            "extend_kv_close": bool(extend_kv_close),
            "top1_match": bool(top1_match),
            "single_forward_execution": eager_execution,
            "split_execution": split_execution,
            "routing_valid": bool(routing_valid),
            "passed": bool(
                eager_ids == split_ids
                and logits_close
                and decode_kv_close
                and extend_kv_close
                and top1_match
                and routing_valid
            ),
        })
    return records


def main(argv=None):
    args = parse_args(argv)
    try:
        _validate_args(args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    # The heterogeneous split cases compare a fused eager forward (router
    # sees batch+extend tokens) against the graph decomposition (router
    # sees the extend and decode pieces separately). The router's decode
    # split-K kernel is chosen by token count, and graphs bake that choice
    # in at capture, so the two sides would run different GEMMs whose fp16
    # rounding differences amplify at routing near-ties over 48 layers.
    # Pin the router to the token-count-invariant CUTLASS kernel for this
    # exactness gate; the split kernel's own correctness is covered by its
    # unit tests and the semantic gate (production decode keeps it).
    os.environ["CUTLASS_MOE_ROUTER_SPLIT_MAX_T"] = "0"

    llm = None
    try:
        llm = LLM(
            str(args.model_dir),
            max_num_batched_tokens=args.max_model_len,
            max_num_seqs=max(args.batch_sizes) + 1,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=1,
            enforce_eager=False,
            decode_attention_backend="flash",
            kv_cache_write_backend="triton",
            rms_norm_backend="cutlass",
            qk_norm_rope_backend="cutlass",
            quant_gemm_backend=args.quant_gemm_backend,
        )
        runner = llm.model_runner
        graph_ids_before = {
            batch_size: id(graph)
            for batch_size, graph in runner.graphs.items()
        }
        cases = []
        for batch_size in args.batch_sizes:
            cases.extend(
                _run_batch_case(
                    runner,
                    llm.tokenizer,
                    batch_size,
                    args.logits_atol,
                    args.logits_rtol,
                )
            )
        split_cases = []
        for batch_size in args.batch_sizes:
            split_cases.extend(
                _run_split_case(
                    runner,
                    llm.tokenizer,
                    batch_size,
                    args.split_extend_tokens,
                    args.logits_atol,
                    args.logits_rtol,
                )
            )
        graph_ids_after = {
            batch_size: id(graph)
            for batch_size, graph in runner.graphs.items()
        }
        graph_inventory_stable = graph_ids_before == graph_ids_after
        captured_batch_sizes = sorted(runner.graphs)
        requested_graphs_captured = all(
            batch_size in runner.graphs
            for batch_size in args.batch_sizes
        )
        runner.enforce_eager = False
        runner.execution_policy = "single_forward"
        payload = {
            "schema_version": 2,
            "implementation": "qwen3_moe_cudagraph_dispatcher",
            "model_dir": str(args.model_dir),
            "device_name": torch.cuda.get_device_name(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "heterogeneous_split_cases": split_cases,
            "batch_sizes": args.batch_sizes,
            "num_input_variants": NUM_INPUT_VARIANTS,
            "split_extend_tokens": args.split_extend_tokens,
            "captured_batch_sizes": captured_batch_sizes,
            "graph_inventory_stable": graph_inventory_stable,
            "requested_graphs_captured": requested_graphs_captured,
            "decode_attention_backend": runner.decode_attention_backend,
            "kv_cache_write_backend": runner.kv_cache_write_backend,
            "rms_norm_backend": runner.rms_norm_backend,
            "qk_norm_rope_backend": runner.qk_norm_rope_backend,
            "quant_gemm_backend": runner.quant_gemm_backend,
            "logits_atol": args.logits_atol,
            "logits_rtol": args.logits_rtol,
            "cases": cases,
            "passed": bool(
                graph_inventory_stable
                and requested_graphs_captured
                and all(case["passed"] for case in cases)
                and all(case["passed"] for case in split_cases)
            ),
        }
    except (AssertionError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    finally:
        if llm is not None:
            llm.model_runner.enforce_eager = False
            llm.model_runner.execution_policy = "single_forward"
            atexit.unregister(llm.exit)
            llm.exit()

    serialized = json.dumps(
        payload, indent=2, ensure_ascii=False, sort_keys=True
    )
    print(serialized)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(serialized + "\n")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
