#!/usr/bin/env python
"""Validate Qwen3-MoE pure-decode CUDA Graph replay against eager."""

from __future__ import annotations

import argparse
import atexit
import json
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
            "Compare real Qwen3-MoE pure-decode eager logits/KV writes "
            "with CUDA Graph replay."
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
    parser.add_argument("--logits-atol", type=float, default=1e-3)
    parser.add_argument("--logits-rtol", type=float, default=1e-4)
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


def main(argv=None):
    args = parse_args(argv)
    try:
        _validate_args(args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    llm = None
    try:
        llm = LLM(
            str(args.model_dir),
            max_num_batched_tokens=args.max_model_len,
            max_num_seqs=max(args.batch_sizes),
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=1,
            enforce_eager=False,
            decode_attention_backend="flash",
            kv_cache_write_backend="triton",
            rms_norm_backend="cutlass",
            qk_norm_rope_backend="cutlass",
            quant_gemm_backend="cutlass",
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
        payload = {
            "schema_version": 1,
            "implementation": "qwen3_moe_pure_decode_cudagraph",
            "model_dir": str(args.model_dir),
            "device_name": torch.cuda.get_device_name(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "batch_sizes": args.batch_sizes,
            "num_input_variants": NUM_INPUT_VARIANTS,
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
            ),
        }
    except (AssertionError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    finally:
        if llm is not None:
            llm.model_runner.enforce_eager = False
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
