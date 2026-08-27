#!/usr/bin/env python
"""Load Qwen3-MoE once and run repeated full-stack prefill forwards."""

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
from nanovllm.models.qwen3_moe_reference import Qwen3MoeReferenceBackend
from nanovllm.utils.context import (
    AttentionMetadata,
    reset_context,
    set_context,
)
from nanovllm.utils.qwen3_moe_loader import (
    load_qwen3_moe_resident_model,
)


DEFAULT_PROMPT = "用一句话解释混合专家模型。"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Load all Qwen3-MoE weights once, then repeat a full 48-layer "
            "prefill forward without checkpoint I/O."
        )
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--backend",
        choices=("cutlass", "reference"),
        default="cutlass",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.repeats <= 0:
        print("error: --repeats must be positive", file=sys.stderr)
        return 2

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("error: CUDA device requested but CUDA is unavailable", file=sys.stderr)
        return 2
    if args.backend == "cutlass" and device.type != "cuda":
        print("error: CUTLASS backend requires a CUDA device", file=sys.stderr)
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
        input_ids = encoded["input_ids"][0].to(
            device=device,
            dtype=torch.int64,
        )
    except (FileNotFoundError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    backend = (
        Qwen3MoeCutlassBackend()
        if args.backend == "cutlass"
        else Qwen3MoeReferenceBackend()
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    load_started = time.perf_counter()
    try:
        spec, model = load_qwen3_moe_resident_model(
            args.model_dir,
            backend,
            device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    except (FileNotFoundError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    load_ms = (time.perf_counter() - load_started) * 1000

    positions = torch.arange(
        input_ids.numel(),
        dtype=torch.int64,
        device=device,
    )
    forward_ms = []
    last_logits = None
    cu_seqlens = torch.tensor(
        [0, input_ids.numel()],
        dtype=torch.int32,
        device=device,
    )
    set_context(
        AttentionMetadata(
            num_extend_tokens=input_ids.numel(),
            extend_cu_seqlens_q=cu_seqlens,
            extend_cu_seqlens_k=cu_seqlens,
            max_extend_seqlen_q=input_ids.numel(),
            max_extend_seqlen_k=input_ids.numel(),
        )
    )
    try:
        with torch.inference_mode():
            for _ in range(args.repeats):
                started = time.perf_counter()
                hidden_states = model(input_ids, positions)
                logits = model.compute_logits(hidden_states)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                forward_ms.append((time.perf_counter() - started) * 1000)
                last_logits = logits[-1]
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    finally:
        reset_context()

    if last_logits is None or not torch.isfinite(last_logits).all().item():
        print("error: LM head produced non-finite logits", file=sys.stderr)
        return 1
    top_values, top_ids = torch.topk(last_logits, k=5)
    selected_token_id = int(top_ids[0].item())
    resident_bytes = sum(
        buffer.numel() * buffer.element_size()
        for buffer in model.buffers()
    )
    payload = {
        "schema_version": 1,
        "implementation": f"qwen3_moe_resident_{args.backend}_v0",
        "attention_core": "flash_attention_varlen_prefill",
        "execution_mode": "tp1_eager_resident",
        "model_dir": str(args.model_dir),
        "device": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else str(device)
        ),
        "prompt": args.prompt,
        "prompt_tokens": int(input_ids.numel()),
        "num_layers": spec.num_hidden_layers,
        "registered_buffers": len(tuple(model.named_buffers())),
        "resident_weight_bytes": resident_bytes,
        "load_ms": load_ms,
        "forward_ms": forward_ms,
        "top_token_ids": top_ids.tolist(),
        "top_logits": top_values.tolist(),
        "selected_token_id": selected_token_id,
        "completion": tokenizer.decode(
            [selected_token_id],
            skip_special_tokens=True,
        ),
        "peak_gpu_memory_mb": (
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else None
        ),
        "passed": True,
    }
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    print(serialized)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(serialized + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
