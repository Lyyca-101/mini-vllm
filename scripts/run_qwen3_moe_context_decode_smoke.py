#!/usr/bin/env python
"""Run resident Qwen3-MoE prefill followed by CUTLASS paged decode."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nanovllm.models.qwen3_moe_cutlass import Qwen3MoeCutlassBackend
from nanovllm.utils.context import (
    AttentionMetadata,
    reset_context,
    set_context,
)
from nanovllm.utils.qwen3_moe_loader import (
    load_qwen3_moe_resident_model,
)


DEFAULT_PROMPT = "用一句话解释混合专家模型。"
BLOCK_SIZE = 256


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run one FlashAttention prefill and one or more CUTLASS paged "
            "decode steps with a resident Qwen3-MoE model."
        )
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--decode-steps", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args(argv)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main(argv=None):
    args = parse_args(argv)
    if args.decode_steps <= 0:
        print("error: --decode-steps must be positive", file=sys.stderr)
        return 2
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        print("error: context decode smoke requires CUDA", file=sys.stderr)
        return 2

    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_dir,
            local_files_only=True,
        )
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=args.thinking,
            return_tensors="pt",
        )
        prompt_ids = encoded["input_ids"][0].to(
            device=device,
            dtype=torch.int64,
        )
    except (FileNotFoundError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    total_tokens = prompt_ids.numel() + args.decode_steps
    if total_tokens > BLOCK_SIZE:
        print(
            f"error: v0 smoke supports at most {BLOCK_SIZE} total tokens",
            file=sys.stderr,
        )
        return 2

    backend = Qwen3MoeCutlassBackend()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    load_started = time.perf_counter()
    try:
        spec, model = load_qwen3_moe_resident_model(
            args.model_dir,
            backend,
            device,
        )
        _sync(device)
    except (FileNotFoundError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    load_ms = (time.perf_counter() - load_started) * 1000

    kv_cache = torch.empty(
        (
            2,
            spec.num_hidden_layers,
            1,
            BLOCK_SIZE,
            spec.num_key_value_heads,
            spec.head_dim,
        ),
        dtype=torch.float16,
        device=device,
    )
    for layer_index, layer in enumerate(model.layers):
        layer.attn.k_cache = kv_cache[0, layer_index]
        layer.attn.v_cache = kv_cache[1, layer_index]

    prompt_tokens = int(prompt_ids.numel())
    cu_seqlens = torch.tensor(
        [0, prompt_tokens],
        dtype=torch.int32,
        device=device,
    )
    set_context(
        AttentionMetadata(
            slot_mapping=torch.arange(
                prompt_tokens,
                dtype=torch.int32,
                device=device,
            ),
            num_extend_tokens=prompt_tokens,
            extend_cu_seqlens_q=cu_seqlens,
            extend_cu_seqlens_k=cu_seqlens,
            max_extend_seqlen_q=prompt_tokens,
            max_extend_seqlen_k=prompt_tokens,
        )
    )
    generated_ids = []
    decode_records = []
    try:
        with torch.inference_mode():
            positions = torch.arange(
                prompt_tokens,
                dtype=torch.int64,
                device=device,
            )
            started = time.perf_counter()
            hidden_states = model(prompt_ids, positions)
            logits = model.compute_logits(hidden_states)
            _sync(device)
            prefill_ms = (time.perf_counter() - started) * 1000
            first_logits = logits[-1]
            first_token = int(first_logits.argmax().item())
            generated_ids.append(first_token)

            decode_input = first_token
            for step_index in range(args.decode_steps):
                position = prompt_tokens + step_index
                context_length = position + 1
                set_context(
                    AttentionMetadata(
                        slot_mapping=torch.tensor(
                            [position],
                            dtype=torch.int32,
                            device=device,
                        ),
                        single_context_lens=torch.tensor(
                            [context_length],
                            dtype=torch.int32,
                            device=device,
                        ),
                        single_block_tables=torch.tensor(
                            [[0]],
                            dtype=torch.int32,
                            device=device,
                        ),
                    )
                )
                started = time.perf_counter()
                hidden_states = model(
                    torch.tensor(
                        [decode_input],
                        dtype=torch.int64,
                        device=device,
                    ),
                    torch.tensor(
                        [position],
                        dtype=torch.int64,
                        device=device,
                    ),
                )
                decode_logits = model.compute_logits(hidden_states)[-1]
                _sync(device)
                latency_ms = (time.perf_counter() - started) * 1000
                top_values, top_ids = torch.topk(decode_logits, k=5)
                next_token = int(top_ids[0].item())
                generated_ids.append(next_token)
                decode_records.append(
                    {
                        "step": step_index,
                        "position": position,
                        "context_length": context_length,
                        "latency_ms": latency_ms,
                        "input_token_id": decode_input,
                        "selected_token_id": next_token,
                        "top_token_ids": top_ids.tolist(),
                        "top_logits": top_values.tolist(),
                    }
                )
                decode_input = next_token
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    finally:
        reset_context()

    used_cache = kv_cache[:, :, :, :total_tokens]
    decode_logits_finite = all(
        torch.isfinite(torch.tensor(record["top_logits"])).all().item()
        for record in decode_records
    )
    passed = bool(
        generated_ids
        and torch.isfinite(used_cache).all().item()
        and decode_logits_finite
    )
    payload = {
        "schema_version": 1,
        "implementation": "qwen3_moe_resident_context_cutlass_v0",
        "prefill_attention": "flash_attention_varlen",
        "decode_attention": "cutlass_paged_decode",
        "kv_cache_write": "cutlass",
        "execution_mode": "tp1_eager",
        "model_dir": str(args.model_dir),
        "device": torch.cuda.get_device_name(device),
        "prompt": args.prompt,
        "prompt_tokens": prompt_tokens,
        "block_size": BLOCK_SIZE,
        "load_ms": load_ms,
        "prefill_ms": prefill_ms,
        "decode": decode_records,
        "generated_token_ids": generated_ids,
        "completion": tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ),
        "kv_cache_bytes": kv_cache.numel() * kv_cache.element_size(),
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device) / 2**20,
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
