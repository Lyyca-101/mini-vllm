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

from nanovllm import LLM, SamplingParams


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
            enforce_eager=True,
            decode_attention_backend="cutlass",
            kv_cache_write_backend="cutlass",
            rms_norm_backend="cutlass",
            qk_norm_rope_backend="cutlass",
        )
        init_ms = (time.perf_counter() - started) * 1000
        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_new_tokens,
        )
        step_records = []
        execute_step = llm.execute_step

        def tracked_execute_step():
            scheduled_seqs, scheduler_output = execute_step()
            step_records.append({
                "step_id": scheduler_output.step_id,
                "total_num_scheduled_tokens": (
                    scheduler_output.total_num_scheduled_tokens
                ),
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
    passed = bool(
        len(records) == len(DEFAULT_CASES)
        and output_prefix_match
        and all(record["completion_token_ids"] for record in records)
    )
    payload = {
        "schema_version": 2,
        "implementation": "qwen3_moe_minivllm_unified_cutlass_v1",
        "model_dir": str(args.model_dir),
        "execution_path": "LLM.generate/unified",
        "tensor_parallel_size": 1,
        "enforce_eager": True,
        "decode_attention_backend": "cutlass",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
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
        "mixed_shape_step_count": sum(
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
