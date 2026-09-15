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

## Measured Results

All numbers below are from one A800-PCIe-80GB, `Qwen3-30B-A3B-GPTQ-INT4`,
TP=1, FP16 activations; per-case medians over 3 repeats. Raw JSON and the
full methodology live in `docs/kernel_notes/` (see `vs_vllm_ab.md` and
`dense_w4a16_decode_bandwidth.md`).

### End-to-end vs upstream vLLM 0.8.4 (`gptq_marlin`)

Each workload runs N concurrent requests, all sharing the listed prompt
length, each generating 64 tokens (greedy sampling at temperature 0.01).

| Workload | Requests × prompt tokens | TTFT, mini/vllm | TPOT, mini/vllm | Throughput, mini/vllm |
| --- | --- | ---: | ---: | ---: |
| Single stream, short prompt | 1 × 128 | 0.112 / 0.063 s | 1.37x | 0.71x |
| Chat-style concurrency | 4 × 128 | 0.136 / 0.157 s | 0.96x | 1.06x |
| Batch agent / summarization | 16 × 512 | 0.644 / 0.303 s | 0.68x | 1.09x |
| Long-context QA | 4 × 2048 | 0.676 / 0.829 s | 0.97x | 1.11x |
| High concurrency | 32 × 2048 | 4.99 / 0.90 s | **0.59x** | 0.51x |
| High concurrency | 64 × 2048 | 5.81 / 0.97 s | **0.38x** | 0.34x |
| Long documents | 16 × 4096 | 5.34 / 1.68 s | **0.76x** | 0.51x |
| Very long documents | 8 × 8192 | 5.94 / 3.51 s | **0.94x** | 0.67x |

TTFT = time to first token; TPOT = time per output token; throughput =
aggregate output tokens per second. Ratios are mini/vllm, so below 1.0
means mini-vLLM is faster / produces more.

**Decode speed (TPOT) wins across the realistic range**: parity from 4
requests, 32% faster at 16, and 1.7–2.6x faster at 32–64 requests, where
per-token cost is amortized across the batch. Cold load is ~3.9x faster
(22 s vs 88 s). Two honest gaps remain: TTFT under large prefills
(32–64 requests × 2048 tokens, i.e. 65–131K-token prefills — the
chunked-prefill path still runs eager; a captured-graph ceiling of 1.41x
is measured but not yet integrated), and single-stream throughput.
Greedy token agreement 356/372 on the smaller cases (divergences in the
documented routing near-tie family) and 360/360 on the large-batch and
long-context cases.

### Kernel-line progression (4 concurrent requests, 128-token prompts)

| Step | Decode forward | Notes |
| --- | ---: | --- |
| Baseline (v3) | 75.7 ms | grouped W4A16 at 7–10% of measured read bandwidth |
| Warp-tiled mainloop (v6) | 56.1 ms | replaced the reference-grade MMA engine |
| Register-fixed staging (v7) | 53.4 ms | pair-unrolled mainloop kept staging in registers |
| Dense + split-K + fp16 epilogues | 15.08 ms | dense projections moved onto the grouped kernel |
| Router split-K, staged metadata | 13.13 ms | per-kernel breakdown guided the tail cuts |

"Decode forward" is the 48-layer model forward for one decode step of 4
requests, measured inside the CUDA graph on the same GPU. Grouped W4A16
reaches up to ~44% of the measured achievable read bandwidth at decode
batch shapes; the 4-request prefill (extend) forward went 194 → 130 ms
with a further measured 1.41x available from prefill graph capture.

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

| Architecture | Key parameters |
| --- | --- |
| ![Qwen3-30B-A3B architecture: pre-norm decoder layer with GQA attention (QK-Norm + RoPE) and a top-8 MoE feed-forward block, repeated 48 times](assets/qwen3_a3b_architecture.png) | **Type**: decoder-only MoE<br>**Hidden size**: 2048<br>**Layers**: 48<br>**Attention**: GQA, 32 Q / 4 KV heads, head-dim 128<br>**QK-Norm**: per-head RMSNorm<br>**Positions**: RoPE on Q/K<br>**Experts**: 128, top-8 routing<br>**Expert FFN**: SwiGLU, intermediate 768<br>**Vocab**: 151,936<br>**Embeddings**: tied |

The `qwen3_moe` model uses a resident loading path with the CUTLASS
backend (currently requires `tensor_parallel_size=1`). Engine-side
experimental switches are defined on `Config`:

| Switch | Values | Default |
| --- | --- | --- |
| `decode_attention_backend` | `flash` / `cutlass` | `flash` |
| `kv_cache_write_backend` | `triton` / `cutlass` | `triton` |
| `rms_norm_backend` | `torch` / `cutlass` | `torch` |
| `qk_norm_rope_backend` | `torch` / `cutlass` | `torch` |
| `quant_gemm_backend` | `triton` / `cutlass` / `grouped` / `auto` / unset | unset |

An unset `quant_gemm_backend` resolves to the shape-aware `auto` policy
for Qwen3-MoE (see `select_auto_quant_gemm_backend`: attention
projections go to the grouped-kernel dense entry, whose split-K factor
and M-tile are picked per shape) and to `cutlass` for other model
families. The benchmarked combo used for the results above also sets
`kv_cache_write_backend` / `rms_norm_backend` / `qk_norm_rope_backend`
to `cutlass`.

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
