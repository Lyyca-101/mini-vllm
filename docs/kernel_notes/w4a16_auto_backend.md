# Qwen3-MoE dense W4A16 auto backend

## Status

This note records the shape-aware dense W4A16 policy used by the experimental
Qwen3-MoE resident model. The policy keeps FlashAttention for attention and
selects Triton or CUTLASS independently for each dense projection from its
runtime GEMM shape.

The policy is calibrated for the target Qwen3-30B-A3B-GPTQ-Int4 checkpoint on
an NVIDIA A800. Unknown projection shapes conservatively use Triton; this is a
fixed measured policy, not a general-purpose autotuner.

Raw structured results are stored in:

- `results/w4a16_auto_threshold_a800.json`
- `results/qwen3_moe_w4a16_auto_ab_a800.json`
- `results/qwen3_moe_dense_accuracy_auto_a800.json`

## Environment

- GPU: NVIDIA A800 80GB PCIe
- Driver: 590.48.01
- PyTorch: 2.5.1+cu124
- CUDA runtime reported by PyTorch: 12.4
- Git base commit: `7d23bee`
- Checkpoint: `/opt/models/Qwen3-30B-A3B-GPTQ-Int4`
- Dense activation dtype: FP16
- GPTQ group size: 128
- Environment override: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`

## Threshold calibration

The microbenchmark covers all dense attention projection shapes at
`M=1,4,8,16,32,64,128,256,512`, with 20 warmup iterations and 100 measured
iterations per kernel:

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python \
  benchmarks/kernel_bench/bench_w4a16.py \
  --case q_proj kv_proj o_proj \
  --m 1 4 8 16 32 64 128 256 512 \
  --dtype float16 \
  --phase triton cutlass \
  --warmup-iters 20 \
  --bench-iters 100 \
  --seed 20260826 \
  --json-out \
  docs/kernel_notes/results/w4a16_auto_threshold_a800.json
```

The first measured `M` where CUTLASS wins differs by projection shape:

| Projection | Shape `(K, N)` | CUTLASS minimum `M` | Triton p50 at crossover (ms) | CUTLASS p50 (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q | `(2048, 4096)` | 32 | 0.361472 | 0.324608 | 1.114x |
| K/V | `(2048, 512)` | 256 | 0.365568 | 0.337920 | 1.082x |
| O | `(4096, 2048)` | 64 | 0.673792 | 0.661504 | 1.019x |

At `M=512`, CUTLASS speedups are 2.883x for Q, 1.542x for K/V, and
2.472x for O. At `M=4`, CUTLASS is slower for all three shapes. A single
phase-wide threshold would therefore route some projections incorrectly.

The implemented table is:

```text
(K=2048, N=4096): CUTLASS when M >= 32
(K=2048, N= 512): CUTLASS when M >= 256
(K=4096, N=2048): CUTLASS when M >= 64
other shapes:      Triton
```

For the measured end-to-end workload, prefill has `M=512` and selects CUTLASS
for Q/K/V/O, while four-sequence decode has `M=4` and selects Triton for all
four projections.

## End-to-end performance A/B

All profiles use FlashAttention, CUTLASS KV-cache writes, CUTLASS RMSNorm, and
CUTLASS Q/K norm + RoPE. Only the dense W4A16 policy changes. Each profile runs
in an isolated process three times, with order rotated across repetitions:

```text
repeat 0: Triton -> CUTLASS -> auto
repeat 1: CUTLASS -> auto -> Triton
repeat 2: auto -> Triton -> CUTLASS
```

Each process uses this workload and the selected value of
`--quant-gemm-backend`:

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python bench.py \
  --model /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --num-seqs 4 --input-len 128 --output-len 16 \
  --max-model-len 512 --max-num-batched-tokens 512 \
  --engine-max-num-seqs 4 --gpu-memory-utilization 0.5 \
  --temperature 0.00001 --seed 20260920 --enforce-eager \
  --decode-attention-backend flash \
  --kv-cache-write-backend cutlass \
  --rms-norm-backend cutlass \
  --qk-norm-rope-backend cutlass \
  --quant-gemm-backend <triton|cutlass|auto> \
  --json-out <run.json>
```

Profile medians:

| Dense W4A16 | TTFT (ms) | TPOT (ms) | Decode step p50 (ms) | Output token/s |
| --- | ---: | ---: | ---: | ---: |
| Triton | 591.200 | 182.722 | 181.059 | 19.206 |
| CUTLASS | 389.033 | 217.174 | 216.648 | 17.550 |
| auto | 392.015 | 180.258 | 179.264 | 20.672 |

Relative to Triton, auto achieves:

- 1.508x median TTFT speedup.
- 1.076x median output-throughput speedup.
- 1.014x median TPOT speedup.
- 1.010x median decode-step speedup.

The paired output-throughput speedup is 1.094x, 1.042x, and 1.076x across the
three repetitions. Paired TTFT speedup is 1.517x, 1.486x, and 1.509x. Paired
TPOT speedup ranges from 0.979x to 1.033x, so the supported claim is that auto
removes the global-CUTLASS decode regression, not that it materially accelerates
decode at this shape.

## Numerical validation

Exact completion-token agreement with Triton is 9/12 requests for both auto
and global CUTLASS. This reproduces the known near-tied MoE routing behavior;
it is retained as a diagnostic rather than used as the acceptance gate.

The fixed five-case, 48-layer semantic suite compares auto against Triton on
logic, CUDA systems reasoning, mathematics, factual caution, and constrained
generation prompts:

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python \
  scripts/evaluate_qwen3_moe_dense_accuracy.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --manifest benchmarks/quality_prompts/qwen3_moe_dense_accuracy.json \
  --candidate-backend auto \
  --seed 20260923 \
  --json-out \
  docs/kernel_notes/results/qwen3_moe_dense_accuracy_auto_a800.json
```

Measured outcome:

| Metric | Auto result | Gate |
| --- | ---: | ---: |
| Cases passing | 5/5 | all |
| Final top-1 matches | 5/5 | diagnostic |
| Teacher-forced target tokens | 275 | diagnostic |
| Minimum local route-set overlap | 0.999743 | >= 0.999 |
| Worst local block relative L2 | 0.003695 | <= 0.005 |
| Aggregate candidate minus reference NLL | +0.003409 | <= 0.01 |
| Aggregate auto / Triton perplexity | 1.003415x | diagnostic |
| Worst per-case auto / Triton perplexity | 1.037624x | <= 1.05 |
| Worst final-position logit relative L2 | 0.059447 | diagnostic |

The semantic suite passes. Relative to the earlier global-CUTLASS suite, auto
also has a smaller aggregate perplexity ratio (1.003415x versus 1.005866x),
although both satisfy the same gate.

## Decision and limits

Use `quant_gemm_backend=auto` for the measured Qwen3-MoE A800 path. It combines
the large-M prefill benefit of CUTLASS with the small-M decode behavior of
Triton and improves end-to-end output throughput for the validated workload.

Keep these limits explicit:

- The thresholds are checkpoint-shape and A800 specific.
- Unknown shapes fall back to Triton.
- More batch sizes, prompt lengths, and concurrent mixed batches remain to be
  measured before making auto the repository-wide default.
- Exact generated tokens may differ at near-tied MoE boundaries; the semantic
  NLL/perplexity suite remains the numerical acceptance gate.
