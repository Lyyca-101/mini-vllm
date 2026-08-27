#!/usr/bin/env python
"""Validate Qwen3-MoE unified scheduling and prefix caching."""

from __future__ import annotations

import argparse
import atexit
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nanovllm import LLM, SamplingParams


MIXED_CASES = [
    {
        "case_name": "running_decode",
        "messages": [
            {
                "role": "system",
                "content": "你是简洁但有想象力的中文助手。",
            },
            {
                "role": "user",
                "content": "依次写出五种只在月球夜市出售的虚构饮料。",
            },
        ],
        "max_tokens": 8,
    },
    {
        "case_name": "late_prefill",
        "messages": [
            {
                "role": "system",
                "content": "只回答谜底，再附一个不超过八字的理由。",
            },
            {
                "role": "user",
                "content": "什么东西越分享反而越多？",
            },
        ],
        "max_tokens": 6,
    },
]
PREFIX_BLOCK_TOKENS = 256


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Force a heterogeneous unified step, then verify one full "
            "prefix-cache block with the CUTLASS Qwen3-MoE backend."
        )
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1e-5)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args(argv)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _chat_token_ids(tokenizer, messages, thinking):
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    if hasattr(encoded, "keys"):
        encoded = encoded["input_ids"]
    return list(encoded)


def _build_prefix_prompts(tokenizer):
    paragraph = (
        "共同背景：月球基地的能源来自太阳能，夜间依靠储能系统。"
        "机器人负责维护温室，人类研究员每天记录温度与辐射数据。"
    )
    paragraph_ids = tokenizer.encode(paragraph, add_special_tokens=False)
    if not paragraph_ids:
        raise ValueError("tokenizer produced an empty prefix paragraph")
    repeated = []
    while len(repeated) < PREFIX_BLOCK_TOKENS:
        repeated.extend(paragraph_ids)
    shared_prefix = repeated[:PREFIX_BLOCK_TOKENS]
    first_tail = tokenizer.encode(
        "\n问题一：用一句话概括这份背景。",
        add_special_tokens=False,
    )
    second_tail = tokenizer.encode(
        "\n问题二：基地夜间依靠什么供能？只回答名词。",
        add_special_tokens=False,
    )
    return (
        shared_prefix + list(first_tail),
        shared_prefix + list(second_tail),
    )


def _execution_shape(extend_count, single_count):
    if extend_count and single_count:
        return "heterogeneous"
    if extend_count:
        return "extend"
    return "single"


def _submit(llm, records, name, prompt_ids, sampling_params, started):
    seq_id = llm.add_request(prompt_ids, sampling_params)
    records[seq_id] = {
        "request_id": seq_id,
        "case_name": name,
        "submit_time_s": time.perf_counter() - started,
        "prompt_tokens": len(prompt_ids),
        "first_token_time_s": None,
        "finish_time_s": None,
        "completion_token_ids": None,
    }
    return seq_id


def _run_step(llm, records, steps, started, phase):
    _sync()
    step_started = time.perf_counter()
    scheduled_seqs, scheduler_output = llm.execute_step()
    execution_metrics = llm.last_execution_metrics
    if execution_metrics is None:
        raise RuntimeError(
            "model runner did not report execution metrics"
        )
    _sync()
    step_ended = time.perf_counter()
    end_time_s = step_ended - started

    requests = scheduler_output.scheduled_requests
    extend_requests = [
        request for request in requests
        if request.num_scheduled_tokens > 1
    ]
    single_requests = [
        request for request in requests
        if request.num_scheduled_tokens == 1
    ]
    request_state = {
        str(request.request_id): {
            "num_computed_tokens": request.num_computed_tokens,
            "num_scheduled_tokens": request.num_scheduled_tokens,
            "block_table": list(request.block_table),
            "needs_sampling": request.needs_sampling,
        }
        for request in requests
    }

    for seq in scheduled_seqs:
        record = records[seq.seq_id]
        if (
            seq.completion_token_ids
            and record["first_token_time_s"] is None
        ):
            record["first_token_time_s"] = end_time_s
        if seq.is_finished:
            record["finish_time_s"] = end_time_s
            record["completion_token_ids"] = list(
                seq.completion_token_ids
            )

    step = {
        "step_index": len(steps),
        "step_id": scheduler_output.step_id,
        "phase": phase,
        "execution_shape": _execution_shape(
            len(extend_requests), len(single_requests)
        ),
        "latency_ms": (step_ended - step_started) * 1000,
        "extend_request_ids": [
            request.request_id for request in extend_requests
        ],
        "single_request_ids": [
            request.request_id for request in single_requests
        ],
        "extend_token_count": sum(
            request.num_scheduled_tokens
            for request in extend_requests
        ),
        "single_token_count": len(single_requests),
        "total_scheduled_tokens": (
            scheduler_output.total_num_scheduled_tokens
        ),
        "request_state": request_state,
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
    }
    steps.append(step)
    return step


def _run_until_finished(
    llm,
    records,
    steps,
    request_ids,
    started,
    phase,
):
    for _ in range(128):
        if all(records[seq_id]["finish_time_s"] is not None for seq_id in request_ids):
            return
        _run_step(llm, records, steps, started, phase)
    raise RuntimeError(f"{phase} exceeded 128 scheduler steps")


def _finalize_records(tokenizer, records):
    result = []
    for seq_id in sorted(records):
        record = records[seq_id]
        output_tokens = record["completion_token_ids"]
        if output_tokens is None:
            raise RuntimeError(f"request {seq_id} did not finish")
        first = record["first_token_time_s"]
        finish = record["finish_time_s"]
        submit = record["submit_time_s"]
        tpot_s = (
            (finish - first) / (len(output_tokens) - 1)
            if len(output_tokens) > 1
            else None
        )
        result.append(
            {
                **record,
                "completion": tokenizer.decode(output_tokens),
                "ttft_ms": (first - submit) * 1000,
                "latency_ms": (finish - submit) * 1000,
                "tpot_ms": (
                    tpot_s * 1000 if tpot_s is not None else None
                ),
            }
        )
    return result


def main(argv=None):
    args = parse_args(argv)
    if args.max_model_len <= PREFIX_BLOCK_TOKENS:
        print(
            "error: --max-model-len must exceed 256",
            file=sys.stderr,
        )
        return 2

    llm = None
    try:
        load_started = time.perf_counter()
        llm = LLM(
            str(args.model_dir),
            max_num_batched_tokens=args.max_model_len,
            max_num_seqs=4,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=1,
            enforce_eager=True,
            decode_attention_backend="cutlass",
            kv_cache_write_backend="cutlass",
            rms_norm_backend="cutlass",
            qk_norm_rope_backend="cutlass",
        )
        init_ms = (time.perf_counter() - load_started) * 1000
        tokenizer = llm.tokenizer
        records = {}
        steps = []
        benchmark_started = time.perf_counter()
        fixed_sampling = lambda max_tokens: SamplingParams(
            temperature=args.temperature,
            max_tokens=max_tokens,
            ignore_eos=True,
        )

        first_case = MIXED_CASES[0]
        first_ids = _chat_token_ids(
            tokenizer,
            first_case["messages"],
            args.thinking,
        )
        first_request = _submit(
            llm,
            records,
            first_case["case_name"],
            first_ids,
            fixed_sampling(first_case["max_tokens"]),
            benchmark_started,
        )
        _run_step(
            llm,
            records,
            steps,
            benchmark_started,
            "online_heterogeneous",
        )

        second_case = MIXED_CASES[1]
        second_ids = _chat_token_ids(
            tokenizer,
            second_case["messages"],
            args.thinking,
        )
        second_request = _submit(
            llm,
            records,
            second_case["case_name"],
            second_ids,
            fixed_sampling(second_case["max_tokens"]),
            benchmark_started,
        )
        _run_until_finished(
            llm,
            records,
            steps,
            [first_request, second_request],
            benchmark_started,
            "online_heterogeneous",
        )

        prime_prompt, hit_prompt = _build_prefix_prompts(tokenizer)
        if max(len(prime_prompt), len(hit_prompt)) + 2 > args.max_model_len:
            raise ValueError("prefix workload exceeds --max-model-len")

        prime_request = _submit(
            llm,
            records,
            "prefix_prime",
            prime_prompt,
            fixed_sampling(1),
            benchmark_started,
        )
        prime_step = _run_step(
            llm,
            records,
            steps,
            benchmark_started,
            "prefix_prime",
        )
        prime_state = prime_step["request_state"][str(prime_request)]

        hit_request = _submit(
            llm,
            records,
            "prefix_hit",
            hit_prompt,
            fixed_sampling(2),
            benchmark_started,
        )
        hit_step = _run_step(
            llm,
            records,
            steps,
            benchmark_started,
            "prefix_hit",
        )
        hit_state = hit_step["request_state"][str(hit_request)]
        _run_until_finished(
            llm,
            records,
            steps,
            [hit_request],
            benchmark_started,
            "prefix_hit",
        )

        request_results = _finalize_records(tokenizer, records)
        device_name = torch.cuda.get_device_name()
        num_kvcache_blocks = llm.model_runner.config.num_kvcache_blocks
        total_runtime_ms = (
            time.perf_counter() - benchmark_started
        ) * 1000
    except (
        AssertionError,
        FileNotFoundError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        if llm is not None:
            atexit.unregister(llm.exit)
            llm.exit()
        print(f"error: {error}", file=sys.stderr)
        return 2

    atexit.unregister(llm.exit)
    llm.exit()

    heterogeneous_steps = [
        step
        for step in steps
        if step["execution_shape"] == "heterogeneous"
    ]
    prefix_block_reused = bool(
        prime_state["block_table"]
        and hit_state["block_table"]
        and prime_state["block_table"][0]
        == hit_state["block_table"][0]
    )
    prefix_cache_hit = (
        hit_state["num_computed_tokens"] == PREFIX_BLOCK_TOKENS
    )
    dispatcher_metrics_valid = all(
        step["dispatcher_batch_shape"] == step["execution_shape"]
        and step["execution_reason"] == "eager_enforced"
        and step["model_forward_count"] == 1
        and step["graph_replay_decode_tokens"] == 0
        and step["eager_decode_tokens"] == step["single_token_count"]
        and step["eager_extend_tokens"] == step["extend_token_count"]
        and step["fallback_reason"] == "eager_enforced"
        for step in steps
    )
    passed = bool(
        heterogeneous_steps
        and dispatcher_metrics_valid
        and prefix_cache_hit
        and prefix_block_reused
        and all(record["completion_token_ids"] for record in request_results)
    )
    payload = {
        "schema_version": 2,
        "implementation": "qwen3_moe_minivllm_unified_scheduler_cutlass_v1",
        "model_dir": str(args.model_dir),
        "device": device_name,
        "init_ms": init_ms,
        "runtime_ms": total_runtime_ms,
        "temperature": args.temperature,
        "max_model_len": args.max_model_len,
        "num_kvcache_blocks": num_kvcache_blocks,
        "heterogeneous_step_count": len(heterogeneous_steps),
        "prefix_block_tokens": PREFIX_BLOCK_TOKENS,
        "prefix_cached_tokens": hit_state["num_computed_tokens"],
        "prefix_block_reused": prefix_block_reused,
        "dispatcher_metrics_valid": dispatcher_metrics_valid,
        "requests": request_results,
        "steps": steps,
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
