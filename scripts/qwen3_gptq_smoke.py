#!/root/autodl-tmp/venvs/qwen-vllm/bin/python
"""Smoke-test local Qwen3 MoE GPTQ weights with vLLM."""

from __future__ import annotations

import argparse
import atexit
import os
import sys
import time
from pathlib import Path


DEFAULT_MODEL = Path("/opt/models/Qwen3-30B-A3B-GPTQ-Int4")
DEFAULT_PROMPT = "用三句话解释什么是混合专家模型。"
EXPECTED_VENV = Path("/root/autodl-tmp/venvs/qwen-vllm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke-test a local Qwen3 MoE GPTQ checkpoint with vLLM."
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
        default=1024,
        help="Maximum number of generated tokens, default: 1024.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=4096,
        help="Maximum model context length, default: 4096.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="Fraction of GPU memory available to vLLM, default: 0.9.",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs used for tensor parallelism, default: 1.",
    )
    parser.add_argument(
        "--quantization",
        choices=("auto", "gptq", "gptq_marlin"),
        default="auto",
        help="Quantization backend; auto reads the checkpoint config.",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable the Qwen3 thinking-mode chat template.",
    )
    parser.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use eager execution for a faster, simpler smoke-test startup.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed.")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> Path:
    model_path = args.model.expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"model directory not found: {model_path}")
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive")
    if args.max_model_len <= 0:
        raise ValueError("--max-model-len must be positive")
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("--gpu-memory-utilization must be in (0, 1]")
    if args.tensor_parallel_size <= 0:
        raise ValueError("--tensor-parallel-size must be positive")
    return model_path


def normalize_omp_threads() -> None:
    """Avoid libgomp rejecting AutoDL's OMP_NUM_THREADS=0 default."""
    try:
        valid = int(os.environ.get("OMP_NUM_THREADS", "")) > 0
    except ValueError:
        valid = False
    if not valid:
        os.environ["OMP_NUM_THREADS"] = "1"


def main() -> None:
    args = parse_args()
    model_path = validate_args(args)
    normalize_omp_threads()

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this vLLM smoke test")

    active_prefix = Path(sys.prefix).resolve()
    if active_prefix != EXPECTED_VENV:
        print(
            f"Warning: expected Python environment {EXPECTED_VENV}, "
            f"but running from {active_prefix}",
            file=sys.stderr,
        )

    print(f"Python: {sys.executable}")
    print(f"vLLM: {vllm.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Model: {model_path}")
    print("Loading vLLM engine...")

    free_before, _ = torch.cuda.mem_get_info()
    started = time.perf_counter()
    llm = LLM(
        model=str(model_path),
        tokenizer=str(model_path),
        task="generate",
        dtype="auto",
        quantization=None if args.quantization == "auto" else args.quantization,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
        trust_remote_code=False,
    )
    shutdown_engine = llm.llm_engine.engine_core.shutdown
    atexit.register(shutdown_engine)
    load_seconds = time.perf_counter() - started
    free_after, _ = torch.cuda.mem_get_info()

    tokenizer = llm.get_tokenizer()
    messages = [{"role": "user", "content": args.prompt}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=args.thinking,
    )
    sampling_params = SamplingParams(
        max_tokens=args.max_new_tokens,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        seed=args.seed,
    )

    print(f"Loaded in {load_seconds:.1f}s")
    print(
        "Approximate GPU memory delta: "
        f"{max(0, free_before - free_after) / 2**30:.2f} GiB"
    )
    print("Generating...")

    started = time.perf_counter()
    request_output = llm.generate(
        prompt,
        sampling_params=sampling_params,
        use_tqdm=False,
    )[0]
    elapsed = time.perf_counter() - started
    completion = request_output.outputs[0]
    token_count = len(completion.token_ids)

    print("\n回答：")
    print(completion.text)
    print(f"\n生成 {token_count} tokens，用时 {elapsed:.2f}s")
    print(f"速度：{token_count / elapsed:.2f} tokens/s")

    shutdown_engine()
    atexit.unregister(shutdown_engine)


if __name__ == "__main__":
    main()
