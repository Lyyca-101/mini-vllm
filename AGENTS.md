# AGENTS.md

This file provides guidance to coding agents working in this repository.

## Project Overview

Nano-vLLM is a lightweight vLLM implementation built from scratch in a small,
readable Python codebase. It already provides a realistic inference stack with
offline generation, request scheduling, paged KV cache management, prefix
caching, tensor parallelism, CUDA graph capture, and an OpenAI-compatible
serving path.

The current project direction is narrower than building a complete vLLM clone.
Treat mini-vLLM as an experimental platform for LLM inference hot kernels. The
existing engine, server, and benchmarks are workload generators and end-to-end
validation tools for CUDA/Triton work.

When older documentation and the current roadmap differ, use `TODO.md` as the
source of truth for project priorities.

## Current Priorities

Work on the following tracks in this order unless the user requests otherwise:

1. **Paged decode attention**
   - Reproduce decode attention shapes with a PyTorch reference.
   - Support paged KV cache, random block tables, GQA, FP16, and BF16.
   - Implement and profile a Triton/CUDA decode attention kernel.
   - Integrate it behind an explicit experimental switch before considering a
     default-path replacement.
2. **MoE dispatch and grouped GEMM**
   - Start with deterministic synthetic Qwen3-MoE-shaped workloads.
   - Build naive dispatch/combine references before optimized kernels.
   - Separate dispatch, expert compute, and combine timings.
3. **W4A16 / INT4 dequant GEMM**
   - Define and validate a minimal packed INT4 layout with group-wise scales.
   - Compare fused dequant GEMM against dequantize-then-matmul references.
   - Cover both small-M decode and larger-M prefill shapes.

Every kernel track should produce all of the following:

- A correctness reference and targeted tests.
- A standalone microbenchmark.
- Structured benchmark output.
- A profiling note with hardware and software context.
- An explanation of workload-level or end-to-end impact.

## Non-Goals

Do not expand these areas unless they directly enable a kernel input,
benchmark, profiling workflow, or an explicit user request:

- A complete production-grade vLLM clone.
- Additional OpenAI API surface such as chat completions or tool calling.
- Multi-model serving or speculative decoding.
- A complete MoE model loader.
- A complete AWQ/GPTQ serving stack.
- Broad model support without a concrete kernel objective.
- GuideLLM presentation or HTML report features.

Qwen3-30B-A3B is currently a source of realistic MoE shapes, not a near-term
full-model integration target.

## Repository Evolution

Recent Git history establishes the context for current work:

- The inference core gained LLaMA-family support, mixed prefill/decode
  scheduling, and expanded offline benchmarks.
- The repository added a minimal OpenAI-compatible server, SSE streaming,
  GuideLLM tooling, and an AutoDL deployment workflow.
- The latest direction-setting work added the CUDA kernel roadmap, Ampere
  hardware notes, Qwen3-MoE quantization math notes, and a Qwen3 GPTQ smoke
  test.

Preserve the inference and serving features as validation infrastructure. New
feature work should now favor kernel correctness, measurement, and performance
explanation over horizontal API expansion.

## Architecture Overview

### Engine Layer (`nanovllm/engine/`)

- **`llm_engine.py`**: Coordinates request submission, scheduling, generation,
  and tensor-parallel worker processes.
- **`scheduler.py`**: Schedules prefill and decode work, including mixed
  batching and KV-cache-driven preemption.
- **`model_runner.py`**: Loads models, prepares prefill/decode inputs, allocates
  KV cache, and captures CUDA graphs.
- **`block_manager.py`**: Manages reference-counted KV cache blocks and prefix
  caching.
- **`sequence.py`**: Tracks prompt/completion tokens, block tables, and sequence
  status.

### Model and Layer Code

- **`nanovllm/models/`**: Contains Qwen3 and LLaMA-family model definitions.
- **`nanovllm/layers/attention.py`**: Uses Flash Attention for prefill/decode
  and a Triton kernel for KV-cache writes.
- **`nanovllm/layers/linear.py`**: Implements tensor-parallel projection
  layers.
- **`nanovllm/layers/sampler.py`**: Implements compiled temperature sampling.
- **`nanovllm/utils/context.py`**: Passes attention metadata through a global
  context rather than every layer signature.
- **`nanovllm/utils/loader.py`**: Loads safetensors weights, including packed
  projection mappings.

### Existing Workload and Deployment Entrypoints

- `example.py`: Basic offline inference.
- `bench.py`: Detailed offline benchmark with request and scheduler metrics.
- `bench_sweep.py`: Sequence-count benchmark sweep.
- `bench_mixed.py`: Mixed-versus-disjoint scheduling comparison.
- `serve.py`: OpenAI-compatible serving path.
- `scripts/run_guidellm_streaming_bench.sh`: Streaming server benchmark.
- `scripts/autodl_bootstrap.sh` and `scripts/autodl_smoke_test.sh`: AutoDL setup
  and validation.
- `scripts/qwen3_gptq_smoke.py`: External vLLM smoke test for a local Qwen3 MoE
  GPTQ checkpoint; it is not mini-vLLM quantized-loader support.

## Planned Kernel Layout

Use the layout from `TODO.md` when introducing the kernel playground:

```text
kernels/
  attention/
  moe/
  quant_gemm/
benchmarks/
  kernel_bench/
docs/
  kernel_notes/
```

These directories are roadmap items and may not exist yet. Do not create all of
them speculatively for a task that needs only one focused path. When a directory
is added, give it a short README that states its purpose and run entrypoint.

## Installation and Commands

### Platform Python Interpreter

Before running any repository Python command, read `.agents/platform.md`
completely and use the exact interpreter recorded in its `python_interpreter`
field. Treat that file as the platform-specific insertion point; do not fall
back to `python`, `python3`, or a previously remembered path while it exists.
If the file is missing or its interpreter is not executable, stop and report
the configuration problem instead of guessing an environment.

The examples below use `<python_interpreter>` as a placeholder for that field.

For development:

```bash
<python_interpreter> -m pip install -e .
```

Install server dependencies only when working on the server path:

```bash
<python_interpreter> -m pip install -e '.[server]'
```

All repository Python commands must use the configured interpreter:

```bash
<python_interpreter> example.py
<python_interpreter> bench.py --help
<python_interpreter> bench_sweep.py --help
<python_interpreter> bench_mixed.py --help
```

Most engine and benchmark paths require CUDA, compatible model weights, and
GPU-specific dependencies such as Flash Attention. Do not imply that a GPU
benchmark ran when only static or CPU-side checks were possible. Do not
download models or dependencies without the user's approval.

## Validation Standards

Define success before implementation and verify in proportion to the change.

### General Changes

- Run the narrowest relevant check first.
- Exercise CLI parsing with `--help` for changed command-line tools.
- Use deterministic seeds for generated workloads.
- Report commands that were run and clearly state hardware-dependent checks
  that could not be run.

### Kernel Changes

- Start from a simple PyTorch reference.
- Test representative shapes and boundary cases, not only one happy path.
- For paged attention, include non-contiguous/random block tables and GQA.
- Report maximum and mean numerical error with dtype-appropriate tolerances.
- Include warmup iterations before timing.
- Synchronize CUDA around measurements when asynchronous execution would make
  timing inaccurate.
- Fail with a clear CUDA/GPU error when a GPU benchmark cannot run; do not
  silently skip it.

### Benchmark Output

Kernel microbenchmarks should support `--json-out` and converge on these fields:

```text
kernel_name
case_name
dtype
shape
warmup_iters
bench_iters
latency_avg_ms
latency_p50_ms
latency_p90_ms
latency_p99_ms
throughput_tokens_per_s
bandwidth_gb_per_s
tflops
device_name
torch_version
cuda_version
git_commit
```

Use `null` for metrics that are not meaningful for a case; do not fabricate
values. Keep units in field names and preserve raw structured output so results
can be compared across commits and GPUs.

### Profiling Notes

Record the baseline, optimized implementation, input shapes, GPU model, dtype,
software versions, and exact commands. For Nsight Compute work, capture at
least achieved occupancy, DRAM throughput, L2 hit rate, register count, shared
memory use, and warp stall reasons. End with an evidence-backed classification:
memory-bound, compute-bound, launch-bound, or dispatch-bound.

Performance claims require reproducible measurements. Never state an
improvement percentage without recording the baseline, optimized result, shape,
hardware, and measurement method.

## Implementation Guidelines

### Think Before Coding

Do not assume or hide uncertainty. Before implementing:

- State material assumptions and success criteria.
- Surface interpretations that would lead to meaningfully different changes.
- Prefer a simpler approach when it meets the same goal.
- Ask when missing information would make a reasonable implementation risky.

### Simplicity First

Write the minimum code that solves the requested problem:

- Do not add speculative features or configuration.
- Do not create abstractions for a single use.
- Establish correctness before optimization.
- Keep reference implementations readable even when optimized kernels are not.
- If an implementation becomes much larger than the problem requires, simplify
  it before proceeding.

### Surgical Changes

Touch only what the task requires:

- Do not refactor adjacent code or reformat unrelated files.
- Match the style and language of the file being edited.
- Preserve unrelated working-tree changes.
- Remove imports, variables, or helpers made unused by your own change.
- Mention unrelated issues instead of fixing them without authorization.

Every changed line should trace back to the user's request or to verification
needed for that request.

### Goal-Driven Execution

For multi-step work, use a short plan with a verification point for each step.
For bugs, reproduce the failure before fixing it when practical. For
optimizations, establish a correct baseline before measuring or tuning. Continue
until the stated success criteria pass or a concrete external blocker remains.

## Git and Workspace Rules

1. Never commit code silently. Before any commit, show the proposed files and
   commit message, then obtain explicit user approval.
2. Do not add `Co-Authored-By` trailers to commit messages.
3. Inspect `git status` before editing and preserve pre-existing user changes.
4. Do not use destructive Git or filesystem commands to clean the workspace.
5. Review the final diff and ensure it contains only task-related changes.

## Communication and Documentation

- Communicate with the user in Chinese (中文).
- Keep this guidance file in English to match `CLAUDE.md`.
- Match the established language of other documentation files.
- Separate measured results from hypotheses and clearly label inferences.
- When handing off work, summarize the outcome, changed files, validation, and
  any remaining hardware-dependent checks.
