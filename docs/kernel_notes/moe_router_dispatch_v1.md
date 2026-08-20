# Qwen3-MoE Router → Dispatch V1

## Scope

This note records the first direct CUTLASS Router V1 to CuTe stable dispatch V1
path. Router emits INT32 expert ids and FP16 route weights. Dispatch consumes
those tensors directly, without a dtype conversion or host synchronization.

The implementation remains a composition of the existing Router and dispatch
kernels; it is not a fused kernel.

## Environment

- Date: 2026-08-21
- GPU: NVIDIA A800 80GB PCIe
- Driver: 590.48.01
- PyTorch: 2.5.1+cu124
- CUDA runtime reported by PyTorch: 12.4
- CUTLASS: source tree at `/root/CUTLASS`; revision unavailable
- Repository baseline: `cde96a4` plus the uncommitted V1 integration
- Dtype: FP16 hidden states, Router weights, logits, and route weights
- Shape: `H=2048, E=128, top-k=8`
- Timing: CUDA Events, 20 warmup iterations, 100 measured iterations

The platform exports an invalid default `OMP_NUM_THREADS=0`, so all measured
commands explicitly override it with `OMP_NUM_THREADS=1`.

## Command

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B benchmarks/kernel_bench/bench_moe_router_dispatch.py --warmup-iters 20 --bench-iters 100 --json-out docs/kernel_notes/results/moe_router_dispatch_v1_a800.json
```

## Correctness

The benchmark uses two complementary comparisons:

1. Router logits and selected experts are compared with the PyTorch Router
   reference. The CUDA top-k stage must also exactly match a stable oracle
   computed from its own CUTLASS logits.
2. Dispatch is compared with a stable PyTorch dispatch constructed from the
   actual CUDA Router outputs. This isolates dispatch correctness from small
   GEMM rounding differences.

Across all 28 phase results:

- Dispatch hidden states: exact, maximum absolute error 0.
- Dispatch route weights: exact, maximum absolute error 0.
- Dispatch expert/token/route metadata: exact.
- Router logits maximum absolute error: 0.0078125.
- Router top-k set match versus PyTorch: at least 0.99609375.
- Router top-k order match versus PyTorch: at least 0.75.
- Router weights versus the oracle for CUTLASS logits: maximum absolute error
  0.0001220703125.

The lower order-match value occurs when close logits exchange order; the
selected expert set remains above the explicit 0.99 acceptance threshold.

## A800 results

All values below are P50 latency in milliseconds. Speedup compares the complete
CUTLASS Router → dispatch path with the PyTorch Router + stable-sort dispatch
reference.

| tokens | PyTorch | Router | dispatch | full | full speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.356352 | 0.038912 | 0.053248 | 0.072704 | 4.90x |
| 4 | 0.378880 | 0.038912 | 0.053248 | 0.072704 | 5.21x |
| 16 | 0.389632 | 0.038912 | 0.053248 | 0.073728 | 5.28x |
| 128 | 0.385024 | 0.041984 | 0.053248 | 0.073728 | 5.22x |
| 512 | 0.437248 | 0.043008 | 0.053248 | 0.073728 | 5.93x |
| 2048 | 0.754688 | 0.050176 | 0.092160 | 0.129024 | 5.85x |
| 4096 | 1.172480 | 0.059392 | 0.147456 | 0.198656 | 5.90x |

The isolated phase measurements are diagnostic and are not expected to sum
exactly to the full measurement because allocations, allocator reuse, and
cross-kernel dependencies differ between the measured callables.

Raw structured data:
`docs/kernel_notes/results/moe_router_dispatch_v1_a800.json`.

## Interpretation and next optimization

For 1–512 tokens, full latency is nearly flat at 0.073 ms, which is evidence of
a launch/dispatch-dominated regime. At 2048–4096 tokens, dispatch grows faster
than Router and becomes the larger isolated phase.

The current dispatch materializes `T * top_k` copies of each 2048-element
hidden vector. At 4096 tokens that logical copy covers 64 Mi FP16 elements
(128 MiB read plus 128 MiB write before metadata traffic). This is logical
tensor traffic, not a claim about measured DRAM traffic because NCU counters are
unavailable.

The next optimization should therefore remove the physical hidden-state scatter:
produce stable `token_indices` and `expert_offsets`, then let grouped W4A16
load the original hidden row indirectly. Compare that indexed path against the
current materialized-dispatch path before considering Router/top-k fusion.
