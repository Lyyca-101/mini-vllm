# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Nano-vLLM is a lightweight vLLM implementation built from scratch in ~1,200 lines of Python. It provides fast offline inference with optimizations like prefix caching, tensor parallelism, torch compilation, and CUDA graph.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

Or for development:
```bash
pip install -e .
```

## Running Examples

All Python commands must use `/usr/bin/python3` as the interpreter.

```bash
/usr/bin/python3 example.py    # Basic usage example
/usr/bin/python3 bench.py      # Benchmark script
```

## Architecture Overview

The codebase is organized into the following key components:

### Engine Layer (`nanovllm/engine/`)

The engine orchestrates inference and is the core of the system:

- **`llm_engine.py`**: Main entry point (`LLM` class). Handles request submission, scheduling coordination, and multi-GPU tensor parallel setup via multiprocessing.
- **`scheduler.py`**: Manages sequence scheduling between prefill and decode phases. Implements preemption when KV cache is exhausted.
- **`model_runner.py`**: Loads model, allocates KV cache, prepares inputs for prefill/decode, and captures CUDA graphs for decode optimization.
- **`block_manager.py`**: Manages KV cache blocks with prefix caching via xxhash. Blocks are reference-counted and can be shared across sequences.
- **`sequence.py`**: Represents a generation sequence with token tracking, block table, and status (WAITING/RUNNING/FINISHED).

### Model Layer (`nanovllm/models/`)

Currently supports Qwen3 models:
- **`qwen3.py`**: Implements `Qwen3ForCausalLM` with tensor parallelism support. Uses packed QKV projections and merged gate/up projections.

### Layers (`nanovllm/layers/`)

Custom layer implementations optimized for inference:

- **`attention.py`**: Uses Flash Attention 2 (`flash_attn_varlen_func` for prefill, `flash_attn_with_kvcache` for decode). Includes Triton kernel for KV cache storage.
- **`linear.py`**: Tensor parallel linear layers (`QKVParallelLinear`, `RowParallelLinear`, `MergedColumnParallelLinear`).
- **`sampler.py`**: Temperature-based sampling with `torch.compile` optimization.

### Utilities (`nanovllm/utils/`)

- **`context.py`**: Thread-local context for passing attention metadata (cu_seqlens, slot_mapping, block_tables) between model runner and attention layers.
- **`loader.py`**: Loads safetensors weights with support for packed module weight loading.

## Key Design Patterns

### Context-based Metadata Passing
The `Context` dataclass holds attention metadata (is_prefill, cu_seqlens, slot_mapping, block_tables) and is accessed globally via `get_context()`/`set_context()`. This avoids passing parameters through every layer.

### Prefix Caching
The `BlockManager` computes hashes of token blocks using xxhash. When a block's hash matches an existing cached block, the KV cache is reused without recomputation.

### CUDA Graph Capture
For decode phase, CUDA graphs are captured at batch sizes [1, 2, 4, 8, 16, 32, ...] up to `max_num_seqs`. This eliminates kernel launch overhead for small batch decode steps.

### Tensor Parallelism
Uses NCCL process group with multiprocessing. Rank 0 coordinates via shared memory communication with other ranks. Linear layers shard weights along appropriate dimensions.

## Configuration Options

Key `Config` parameters (passed to `LLM` constructor):
- `enforce_eager`: Disable CUDA graph capture (useful for debugging)
- `tensor_parallel_size`: Number of GPUs for tensor parallelism (1-8)
- `max_model_len`: Maximum sequence length
- `gpu_memory_utilization`: Fraction of GPU memory for KV cache (default 0.9)
- `kvcache_block_size`: Block size for KV cache (must be multiple of 256)

## Supported Models

Currently only Qwen3 is supported. To add a new model:
1. Create a model file in `nanovllm/models/`
2. Define `packed_modules_mapping` for weight loading
3. Use the existing parallel linear layers and attention implementation
4. Import and use in `model_runner.py`

## Rules

1. Claude Code is NOT allowed to commit code silently. All commits must be explicitly approved by the user before execution. This includes reviewing the commit plan (files, message) and getting explicit confirmation. Do not add Co-Authored-By to commit messages.
2. This CLAUDE.md file must be written in English.
3. Claude Code should communicate with the user in Chinese (中文).

## Behavioral Guidelines

Tradeoff: These guidelines bias toward caution over speed. For trivial tasks, use judgment.

### Think Before Coding

Don't assume. Don't hide confusion. Surface tradeoffs.

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### Simplicity First

Minimum code that solves the problem. Nothing speculative.

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.
- Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### Surgical Changes

Touch only what you must. Clean up only your own mess.

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

### Goal-Driven Execution

Define success criteria. Loop until verified.

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

These guidelines are working if: fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
