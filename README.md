# mini-vLLM

An experimental platform for LLM inference hot kernels. The main line of
work is hand-written CUDA/Triton/CUTLASS kernels for the inference hot
path, with correctness validation, microbenchmarks, profiling, and
end-to-end performance explanation; the full inference engine is kept as
a workload generator and validation harness.

This project is inherited from
[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm); its request
scheduling, paged KV cache, prefix caching, tensor parallelism, CUDA
graph capture, and OpenAI-compatible server form the engine foundation
of this repository.

## Current Tracks

- **W4A16 / INT4 dequant GEMM**: dense projections (CUTLASS and Triton
  variants) and grouped W4A16 GEMM for MoE experts, covering both
  small-M decode and larger-M prefill shapes.
- **MoE dispatch and grouped GEMM**: router top-k, token
  dispatch/combine, and grouped expert compute, with per-stage timing
  and optimization.
- **Paged decode attention and neighbors**: paged GQA decode attention,
  fused QK RMSNorm + RoPE, and KV cache writes.
- **Full-model integration**: a minimal loading path for the
  `Qwen3-30B-A3B-GPTQ-INT4` checkpoint with decode CUDA graphs, and
  comparisons of the custom backends against vLLM.

## Repository Layout

| Path | Description |
| --- | --- |
| `nanovllm/` | Inference engine: mixed prefill/decode scheduling, paged KV cache, prefix caching, TP, CUDA graphs |
| `kernels/attention/` | References and CuTe kernels for paged decode, QK Norm+RoPE, KV cache writes |
| `kernels/moe/` | Router, dispatch/combine, grouped GEMM, grouped W4A16 |
| `kernels/norm/` | RMSNorm |
| `kernels/quant_gemm/` | Dense W4A16 dequant GEMM |
| `benchmarks/kernel_bench/` | Kernel microbenchmarks with structured `--json-out` output |
| `docs/kernel_notes/` | Baseline/optimized comparisons, profiling conclusions, raw results |
| `tests/` | Correctness tests for the engine and kernels |
| `scripts/` | Qwen3-MoE smoke/diagnostic scripts, GuideLLM and AutoDL tooling |

Each kernel track produces: a PyTorch correctness reference, targeted
tests, a microbenchmark, a profiling note, and a workload-level
performance explanation.

## Quick Start

Requires a CUDA GPU, Python 3.10–3.12, PyTorch ≥ 2.4, and flash-attn;
building the CuTe kernels requires `CUTLASS_HOME` pointing to a local
CUTLASS checkout.

```bash
pip install -e .
python example.py          # offline inference smoke test (Qwen3-0.6B)
python bench.py --help     # offline benchmark
python serve.py --help     # OpenAI-compatible server (pip install -e '.[server]')
```

Kernel-side entry points are documented in each directory's README, for
example:

```bash
python benchmarks/kernel_bench/bench_w4a16.py --help
```

## Qwen3-MoE Integration

The `qwen3_moe` model uses a resident loading path with the CUTLASS
backend (currently requires `tensor_parallel_size=1`). Engine-side
experimental switches are defined on `Config`:

| Switch | Values | Default |
| --- | --- | --- |
| `decode_attention_backend` | `flash` / `cutlass` | `flash` |
| `kv_cache_write_backend` | `triton` / `cutlass` | `triton` |
| `rms_norm_backend` | `torch` / `cutlass` | `torch` |
| `qk_norm_rope_backend` | `torch` / `cutlass` | `torch` |
| `quant_gemm_backend` | `triton` / `cutlass` / `auto` / unset | unset |

An unset `quant_gemm_backend` resolves to the shape-aware `auto` policy
for Qwen3-MoE (see `select_auto_quant_gemm_backend`) and to `cutlass`
for other model families.

Smoke and diagnostic scripts live in `scripts/run_qwen3_moe_*.py` and
`scripts/diagnose_qwen3_moe_*.py`.

## Tests and Documentation

```bash
python -m pytest tests/
```

Most tests require a GPU; some also require local model weights.

- Profiling records and performance conclusions: `docs/kernel_notes/`
  (current data was mainly collected on an A800-PCIe-80GB).
- Roadmap and decision log: `TODO.md`.
