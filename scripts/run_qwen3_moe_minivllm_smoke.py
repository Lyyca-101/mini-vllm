#!/usr/bin/env python
"""Run Qwen3-MoE through the public mini-vLLM generation path."""

from __future__ import annotations

import argparse
import atexit
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer
import torch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler_output import ScheduledRequest, SchedulerOutput


DEFAULT_CASES = [
    {
        "case_name": "baseline_moe",
        "messages": [
            {
                "role": "user",
                "content": "用一句话解释混合专家模型。",
            }
        ],
    },
    {
        "case_name": "riddle",
        "messages": [
            {
                "role": "system",
                "content": "你是惜字如金的谜语裁判，只输出谜底，不解释。",
            },
            {
                "role": "user",
                "content": (
                    "有面没有口，有脚没有手，虽有四只脚，"
                    "自己不会走。打一物。"
                ),
            },
        ],
    },
    {
        "case_name": "three_short_sentences",
        "messages": [
            {
                "role": "system",
                "content": "严格遵守用户给出的格式约束。",
            },
            {
                "role": "user",
                "content": (
                    "用恰好三个短句解释为什么月球不会掉到地球上；"
                    "每句不超过十二个汉字。"
                ),
            },
        ],
    },
    {
        "case_name": "science_fiction",
        "messages": [
            {
                "role": "system",
                "content": "你是一位冷幽默科幻作家。",
            },
            {
                "role": "user",
                "content": (
                    "把GPU、月亮和咖啡写进一句不超过二十个汉字的"
                    "微型科幻。"
                ),
            },
        ],
    },
]
EXPECTED_OUTPUT_PREFIX = [105063, 101057]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Exercise scheduler, KV cache, sampling, and CUTLASS Qwen3-MoE "
            "through mini-vLLM LLM.generate()."
        )
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--temperature", type=float, default=1e-5)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument(
        "--decode-attention-backend",
        choices=("flash", "cutlass"),
        default="flash",
    )
    parser.add_argument(
        "--kv-cache-write-backend",
        choices=("triton", "cutlass"),
        default="cutlass",
    )
    parser.add_argument(
        "--rms-norm-backend",
        choices=("torch", "cutlass"),
        default="cutlass",
    )
    parser.add_argument(
        "--qk-norm-rope-backend",
        choices=("torch", "cutlass"),
        default="cutlass",
    )
    parser.add_argument(
        "--quant-gemm-backend",
        choices=("triton", "cutlass", "grouped", "auto"),
        default="auto",
    )
    parser.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args(argv)


def _encode_cases(tokenizer, thinking):
    prompt_token_ids = []
    for case in DEFAULT_CASES:
        token_ids = tokenizer.apply_chat_template(
            case["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        if hasattr(token_ids, "keys"):
            token_ids = token_ids["input_ids"]
        prompt_token_ids.append(list(token_ids))
    return prompt_token_ids


def _make_scheduler_output(step_id, requests):
    requests = tuple(requests)
    return SchedulerOutput(
        step_id=step_id,
        scheduled_requests=requests,
        num_scheduled_tokens={
            request.request_id: request.num_scheduled_tokens
            for request in requests
        },
        total_num_scheduled_tokens=sum(
            request.num_scheduled_tokens for request in requests
        ),
    )


def _make_scheduled_request(
    request_id,
    token_ids,
    computed,
    scheduled,
    block_id,
    needs_sampling,
):
    return ScheduledRequest(
        request_id=request_id,
        num_prompt_tokens=len(token_ids),
        num_computed_tokens=computed,
        num_scheduled_tokens=scheduled,
        token_ids=tuple(token_ids),
        block_table=(block_id,),
        reservation_id=request_id,
        needs_sampling=needs_sampling,
        temperature=1.0,
    )


def _run_logits(runner, scheduler_output):
    return runner.run_with_logits(scheduler_output)


def _compare_heterogeneous_and_disjoint_logits(llm, prompt_token_ids):
    runner = llm.model_runner
    if runner.world_size != 1 or runner.rank != 0:
        raise RuntimeError("logits comparison requires TP=1")
    if runner.kv_cache.size(2) < 2:
        raise RuntimeError("logits comparison requires at least two KV blocks")

    block_a = runner.kv_cache.size(2) - 2
    block_b = runner.kv_cache.size(2) - 1
    tokens_a = prompt_token_ids[0][:5]
    tokens_b = prompt_token_ids[1][:3]
    if len(tokens_a) != 5 or len(tokens_b) != 3:
        raise RuntimeError("logits comparison prompts are unexpectedly short")

    prime_a = _make_scheduled_request(
        1001, tokens_a, 0, 4, block_a, False
    )
    _run_logits(
        runner,
        _make_scheduler_output(1001, (prime_a,)),
    )
    prefix_kv = runner.kv_cache[:, :, block_a].clone()

    single_a = _make_scheduled_request(
        1001, tokens_a, 4, 1, block_a, True
    )
    extend_b = _make_scheduled_request(
        1002, tokens_b, 0, 3, block_b, True
    )
    heterogeneous_ids, heterogeneous_logits = _run_logits(
        runner,
        _make_scheduler_output(1002, (single_a, extend_b)),
    )

    runner.kv_cache[:, :, block_a].copy_(prefix_kv)
    extend_ids, extend_logits = _run_logits(
        runner,
        _make_scheduler_output(1003, (extend_b,)),
    )
    single_ids, single_logits = _run_logits(
        runner,
        _make_scheduler_output(1004, (single_a,)),
    )
    reference_by_id = {
        extend_ids[0]: extend_logits[0],
        single_ids[0]: single_logits[0],
    }
    reference_logits = torch.stack([
        reference_by_id[request_id] for request_id in heterogeneous_ids
    ])
    error = (heterogeneous_logits - reference_logits).abs()
    heterogeneous_top_ids = heterogeneous_logits.argmax(dim=-1)
    reference_top_ids = reference_logits.argmax(dim=-1)
    logits_close = torch.allclose(
        heterogeneous_logits,
        reference_logits,
        rtol=0.02,
        atol=0.25,
    )
    top1_match = torch.equal(heterogeneous_top_ids, reference_top_ids)
    return {
        "candidate": "unified_heterogeneous_eager",
        "reference": "unified_disjoint_eager",
        "request_ids": list(heterogeneous_ids),
        "max_abs_error": float(error.max().item()),
        "mean_abs_error": float(error.mean().item()),
        "heterogeneous_top_token_ids": heterogeneous_top_ids.tolist(),
        "disjoint_top_token_ids": reference_top_ids.tolist(),
        "rtol": 0.02,
        "atol": 0.25,
        "logits_close": bool(logits_close),
        "top1_match": bool(top1_match),
        "passed": bool(logits_close and top1_match),
    }


def main(argv=None):
    args = parse_args(argv)
    if args.max_new_tokens <= 0:
        print("error: --max-new-tokens must be positive", file=sys.stderr)
        return 2
    if args.max_model_len <= args.max_new_tokens:
        print(
            "error: --max-model-len must exceed --max-new-tokens",
            file=sys.stderr,
        )
        return 2
    if (
        args.max_num_batched_tokens is not None
        and args.max_num_batched_tokens <= 0
    ):
        print("error: --max-num-batched-tokens must be positive", file=sys.stderr)
        return 2

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_dir,
            use_fast=True,
            local_files_only=True,
        )
        prompt_token_ids = _encode_cases(tokenizer, args.thinking)
    except (FileNotFoundError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    longest_request = max(map(len, prompt_token_ids)) + args.max_new_tokens
    if longest_request > args.max_model_len:
        print(
            "error: prompt plus generation exceeds --max-model-len",
            file=sys.stderr,
        )
        return 2

    llm = None
    try:
        started = time.perf_counter()
        llm = LLM(
            str(args.model_dir),
            max_num_batched_tokens=(
                args.max_num_batched_tokens
                if args.max_num_batched_tokens is not None
                else args.max_model_len
            ),
            max_num_seqs=len(DEFAULT_CASES),
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=1,
            enforce_eager=args.enforce_eager,
            decode_attention_backend=args.decode_attention_backend,
            kv_cache_write_backend=args.kv_cache_write_backend,
            rms_norm_backend=args.rms_norm_backend,
            qk_norm_rope_backend=args.qk_norm_rope_backend,
            quant_gemm_backend=args.quant_gemm_backend,
        )
        init_ms = (time.perf_counter() - started) * 1000
        # Capture the effective backends while the runner is alive; llm.exit()
        # deletes it before the summary payload is assembled.
        backend_echo = {
            "decode_attention_backend": llm.model_runner.decode_attention_backend,
            "kv_cache_write_backend": llm.model_runner.kv_cache_write_backend,
            "rms_norm_backend": llm.model_runner.rms_norm_backend,
            "qk_norm_rope_backend": llm.model_runner.qk_norm_rope_backend,
            "quant_gemm_backend": llm.model_runner.quant_gemm_backend,
            "quant_gemm_backend_requested": llm.model_runner.quant_gemm_backend_requested,
        }
        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_new_tokens,
        )
        step_records = []
        execute_step = llm.execute_step

        def tracked_execute_step():
            scheduled_seqs, scheduler_output = execute_step()
            execution_metrics = llm.last_execution_metrics
            if execution_metrics is None:
                raise RuntimeError(
                    "model runner did not report execution metrics"
                )
            step_records.append({
                "step_id": scheduler_output.step_id,
                "total_num_scheduled_tokens": (
                    scheduler_output.total_num_scheduled_tokens
                ),
                "dispatcher_batch_shape": execution_metrics.batch_shape,
                "execution_plan": execution_metrics.execution_mode,
                "execution_reason": execution_metrics.decision_reason,
                "model_forward_count": execution_metrics.model_forward_count,
                "graph_replay_decode_tokens": (
                    execution_metrics.graph_replay_decode_tokens
                ),
                "eager_decode_tokens": execution_metrics.eager_decode_tokens,
                "eager_extend_tokens": execution_metrics.eager_extend_tokens,
                "fallback_reason": execution_metrics.fallback_reason,
                "requests": [
                    {
                        "request_id": request.request_id,
                        "num_computed_tokens": request.num_computed_tokens,
                        "num_scheduled_tokens": request.num_scheduled_tokens,
                        "needs_sampling": request.needs_sampling,
                    }
                    for request in scheduler_output.scheduled_requests
                ],
            })
            return scheduled_seqs, scheduler_output

        llm.execute_step = tracked_execute_step
        started = time.perf_counter()
        outputs = llm.generate(
            prompt_token_ids,
            sampling_params,
            use_tqdm=False,
        )
        generation_ms = (time.perf_counter() - started) * 1000
        logits_comparison = _compare_heterogeneous_and_disjoint_logits(
            llm, prompt_token_ids
        )
    except (AssertionError, KeyError, RuntimeError, TypeError, ValueError) as error:
        if llm is not None:
            atexit.unregister(llm.exit)
            llm.exit()
        print(f"error: {error}", file=sys.stderr)
        return 2

    records = []
    atexit.unregister(llm.exit)
    llm.exit()
    for case, prompt_ids, output in zip(
        DEFAULT_CASES,
        prompt_token_ids,
        outputs,
    ):
        records.append(
            {
                "case_name": case["case_name"],
                "messages": case["messages"],
                "prompt_tokens": len(prompt_ids),
                "completion": output["text"],
                "completion_token_ids": output["token_ids"],
            }
        )

    output_prefix_match = (
        records[0]["completion_token_ids"][:2]
        == EXPECTED_OUTPUT_PREFIX
    )
    dispatcher_metrics_valid = all(
        step["execution_reason"] == "eager_enforced"
        and step["model_forward_count"] == 1
        and step["graph_replay_decode_tokens"] == 0
        and step["eager_decode_tokens"] == sum(
            request["num_scheduled_tokens"]
            for request in step["requests"]
            if request["num_scheduled_tokens"] == 1
        )
        and step["eager_extend_tokens"] == sum(
            request["num_scheduled_tokens"]
            for request in step["requests"]
            if request["num_scheduled_tokens"] > 1
        )
        and step["fallback_reason"] == "eager_enforced"
        for step in step_records
    )
    passed = bool(
        len(records) == len(DEFAULT_CASES)
        and output_prefix_match
        and all(record["completion_token_ids"] for record in records)
        and logits_comparison["passed"]
        and dispatcher_metrics_valid
    )
    payload = {
        "schema_version": 2,
        "implementation": "qwen3_moe_minivllm_unified_cutlass_v1",
        "model_dir": str(args.model_dir),
        "execution_path": "LLM.generate/unified",
        "tensor_parallel_size": 1,
        "enforce_eager": args.enforce_eager,
        **backend_echo,
        "thinking": args.thinking,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len,
        "init_ms": init_ms,
        "max_num_batched_tokens": (
            args.max_num_batched_tokens
            if args.max_num_batched_tokens is not None
            else args.max_model_len
        ),
        "generation_ms": generation_ms,
        "dispatcher_metrics_valid": dispatcher_metrics_valid,
        "heterogeneous_shape_step_count": sum(
            any(req["num_scheduled_tokens"] > 1 for req in step["requests"])
            and any(
                req["num_scheduled_tokens"] == 1
                for req in step["requests"]
            )
            for step in step_records
        ),
        "chunked_step_count": sum(
            any(not req["needs_sampling"] for req in step["requests"])
            for step in step_records
        ),
        "steps": step_records,
        "expected_output_prefix": EXPECTED_OUTPUT_PREFIX,
        "output_prefix_match": output_prefix_match,
        "heterogeneous_disjoint_logits": logits_comparison,
        "cases": records,
        "passed": passed,
    }
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    print(serialized)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(serialized + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
