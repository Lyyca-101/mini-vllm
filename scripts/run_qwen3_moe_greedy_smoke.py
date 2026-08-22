#!/usr/bin/env python
"""Greedy full-stack smoke test for the local Qwen3-MoE GPTQ checkpoint."""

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

from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.models.qwen3_moe_cutlass import Qwen3MoeCutlassBackend
from nanovllm.models.qwen3_moe_layer import Qwen3MoeDecoderLayer
from nanovllm.models.qwen3_moe_model import Qwen3MoeForCausalLM
from nanovllm.models.qwen3_moe_reference import Qwen3MoeReferenceBackend
from nanovllm.models.qwen3_moe_stack import Qwen3MoeDecoderStack
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec
from nanovllm.utils.qwen3_moe_loader import (
    load_qwen3_moe_layer_weights,
    load_qwen3_moe_model_io_weights,
)


DEFAULT_PROMPT = "用一句话解释混合专家模型。"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run local-tokenizer greedy generation through embedding, all "
            "decoder layers, final norm, and LM head."
        )
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument(
        "--backend",
        choices=("cutlass", "reference"),
        default="cutlass",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Tokenize prompt directly instead of applying the chat template.",
    )
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args(argv)


def _tokenize(tokenizer, args):
    if args.raw_prompt:
        encoded = tokenizer(args.prompt, return_tensors="pt")
    else:
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=args.thinking,
            return_tensors="pt",
        )
    return encoded["input_ids"][0]


def main(argv=None):
    args = parse_args(argv)
    if args.max_new_tokens <= 0:
        print("error: --max-new-tokens must be positive", file=sys.stderr)
        return 2

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("error: CUDA device requested but CUDA is unavailable", file=sys.stderr)
        return 2
    if args.backend == "cutlass" and device.type != "cuda":
        print("error: CUTLASS backend requires a CUDA device", file=sys.stderr)
        return 2

    config_path = args.model_dir / "config.json"
    model_file = args.model_dir / "model.safetensors"
    try:
        spec = Qwen3MoeCheckpointSpec.from_json(config_path)
        spec.validate_supported_layout()
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_dir,
            local_files_only=True,
        )
        prompt_ids = _tokenize(tokenizer, args)
    except (FileNotFoundError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if prompt_ids.numel() + args.max_new_tokens > spec.max_position_embeddings:
        print("error: requested sequence exceeds max_position_embeddings", file=sys.stderr)
        return 2

    backend = (
        Qwen3MoeCutlassBackend()
        if args.backend == "cutlass"
        else Qwen3MoeReferenceBackend()
    )
    io_load_started = time.perf_counter()
    try:
        model_io_weights = load_qwen3_moe_model_io_weights(
            model_file,
            spec,
            device,
        )
    except (FileNotFoundError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    io_load_ms = (time.perf_counter() - io_load_started) * 1000

    def layer_factory(layer_index):
        weights = load_qwen3_moe_layer_weights(
            model_file,
            spec,
            layer_index,
            device,
        )
        return Qwen3MoeDecoderLayer(
            spec,
            weights,
            backend,
            eps=spec.rms_norm_eps,
        )

    decoder = Qwen3MoeDecoderStack(
        spec,
        range(spec.num_hidden_layers),
        layer_factory,
    )
    model = Qwen3MoeForCausalLM(
        spec,
        model_io_weights,
        decoder,
        backend,
    )
    rotary = get_rope(
        spec.head_dim,
        spec.head_dim,
        spec.max_position_embeddings,
        spec.rope_theta,
    ).to(device)

    input_ids = prompt_ids.to(device=device, dtype=torch.int64)
    prompt_token_ids = input_ids.tolist()
    generated_ids = []
    steps = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        with torch.inference_mode():
            for step_index in range(args.max_new_tokens):
                positions = torch.arange(
                    input_ids.numel(),
                    dtype=torch.int64,
                    device=device,
                )
                started = time.perf_counter()
                outputs = model(
                    input_ids,
                    positions,
                    rotary.cos_sin_cache,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed_ms = (time.perf_counter() - started) * 1000

                last_logits = outputs.logits[-1]
                if not torch.isfinite(last_logits).all().item():
                    raise RuntimeError("LM head produced non-finite logits")
                top_values, top_ids = torch.topk(last_logits, k=5)
                next_token_id = int(top_ids[0].item())
                generated_ids.append(next_token_id)
                steps.append(
                    {
                        "step": step_index,
                        "input_tokens": int(input_ids.numel()),
                        "latency_ms_including_layer_load": elapsed_ms,
                        "top_token_ids": top_ids.tolist(),
                        "top_logits": top_values.tolist(),
                        "selected_token_id": next_token_id,
                    }
                )
                input_ids = torch.cat(
                    (
                        input_ids,
                        torch.tensor(
                            [next_token_id],
                            dtype=torch.int64,
                            device=device,
                        ),
                    )
                )
                if next_token_id == tokenizer.eos_token_id:
                    break
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    completion = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )
    payload = {
        "schema_version": 1,
        "implementation": f"qwen3_moe_full_stack_{args.backend}_greedy_v0",
        "attention_core": "pytorch_causal_gqa_prefill_recompute",
        "kv_cache": False,
        "model_dir": str(args.model_dir),
        "device": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else str(device)
        ),
        "prompt": args.prompt,
        "chat_template": not args.raw_prompt,
        "thinking": args.thinking,
        "prompt_token_ids": prompt_token_ids,
        "prompt_tokens": len(prompt_token_ids),
        "generated_token_ids": generated_ids,
        "completion": completion,
        "model_io_load_ms": io_load_ms,
        "peak_gpu_memory_mb": (
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else None
        ),
        "steps": steps,
        "passed": bool(generated_ids),
    }
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    print(serialized)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(serialized + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
