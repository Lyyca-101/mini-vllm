#!/usr/bin/env python3
"""Run a small Transformers baseline for local Qwen3 MoE GPTQ weights."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

DEFAULT_MODEL = Path("/opt/models/Qwen3-30B-A3B-GPTQ-Int4")
DEFAULT_PROMPT = "用三句话解释什么是混合专家模型。"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke-test a local Qwen3 MoE GPTQ checkpoint with Transformers."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"Local model directory, default: {DEFAULT_MODEL}",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="User prompt.")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum number of generated tokens, default: 64.",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable the Qwen3 thinking-mode chat template.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = args.model.expanduser().resolve()

    if not model_path.is_dir():
        raise FileNotFoundError(f"model directory not found: {model_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this GPTQ smoke test")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )

    print("Loading GPTQ model...")
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype="auto",
        device_map="auto",
        low_cpu_mem_usage=True,
        attn_implementation="flash_attention_2",
    )
    load_seconds = time.perf_counter() - started

    print(f"Loaded in {load_seconds:.1f}s")
    print("Device map:", getattr(model, "hf_device_map", None))
    print(f"GPU allocated: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=args.thinking,
    )

    input_device = model.get_input_embeddings().weight.device
    inputs = tokenizer(text, return_tensors="pt").to(input_device)

    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            use_cache=True,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    input_tokens = inputs["input_ids"].shape[1]
    new_tokens = outputs[0, input_tokens:]
    token_count = new_tokens.numel()

    print("\n回答：")
    print(tokenizer.decode(new_tokens, skip_special_tokens=True))
    print(f"\n生成 {token_count} tokens，用时 {elapsed:.2f}s")
    print(f"速度：{token_count / elapsed:.2f} tokens/s")
    print(f"峰值显存：{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
