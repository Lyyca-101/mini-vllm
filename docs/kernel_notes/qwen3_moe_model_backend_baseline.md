# Qwen3-MoE mini-vLLM model backend A/B baseline

## Status

This is an initial direction-finding measurement, not a release performance
claim. It compares two mini-vLLM backend compositions with the same checkpoint
and synthetic token workload. The full raw output is stored in
`results/qwen3_moe_model_backend_ab_a800.json`.

## Environment

- GPU: NVIDIA A800 80GB PCIe
- Driver: 590.48.01
- PyTorch: 2.5.1+cu124
- CUDA runtime reported by PyTorch: 12.4
- Git base commit: `6edc28e`
- Checkpoint: `/opt/models/Qwen3-30B-A3B-GPTQ-Int4`

The measurement was produced from a dirty worktree containing the backend A/B
implementation described in this note. Commit the implementation and result
together so the final commit identifies the exact code.

## Compared profiles

`hybrid_best` uses:

- FlashAttention paged decode
- CUTLASS KV-cache write
- CUTLASS RMSNorm and Q/K norm + RoPE
- Triton dense W4A16 projections
- CUTLASS Router, Dispatch, grouped W4A16 experts, and Combine

`all_cutlass` differs in two places:

- CUTLASS paged decode
- CUTLASS dense W4A16 projections

## Workload and command

- 4 concurrent sequences
- 128 synthetic prompt tokens per sequence
- 16 generated tokens per sequence
- FP16 Qwen3-30B-A3B GPTQ-INT4 checkpoint
- eager execution
- fixed seed `20260920`
- sampling temperature `1e-5`
- 512-token model and batched-token limits
- warmup uses the measured batch size and two generated tokens so the
  batch-`M=4` Triton decode specialization is compiled before timing

```bash
/root/miniconda3/bin/python \
  scripts/compare_qwen3_moe_model_backends.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --num-seqs 4 \
  --input-len 128 \
  --output-len 16 \
  --max-model-len 512 \
  --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.5 \
  --temperature 0.00001 \
  --seed 20260920 \
  --json-out \
  docs/kernel_notes/results/qwen3_moe_model_backend_ab_a800.json
```

## Measured results

| Metric | hybrid_best | all_cutlass | all-CUTLASS relative result |
| --- | ---: | ---: | ---: |
| Output throughput | 19.271 token/s | 17.549 token/s | 0.911x |
| Total throughput | 173.435 token/s | 157.941 token/s | 0.911x |
| TTFT p50 | 595.825 ms | 395.254 ms | 1.507x speedup |
| TPOT p50 | 181.681 ms | 216.770 ms | 0.838x speedup |
| Decode-step p50 | 181.056 ms | 214.792 ms | 0.843x speedup |
| Prefill-only wall time | 595.806 ms | 395.234 ms | 1.508x speedup |
| Decode-only wall time | 2724.927 ms | 3251.218 ms | 0.838x speedup |
| Peak allocated memory | 41.971 GB | 41.971 GB | equal |
| Peak reserved memory | 42.014 GB | 42.014 GB | equal |

A speedup below 1.0 means all-CUTLASS is slower. On this workload,
all-CUTLASS improves prefill/TTFT substantially, but increases TPOT by 19.3%
and lowers end-to-end output throughput by 8.9%.

## Correctness observation

The exact generated-token gate did not pass:

- 3 of 4 request token sequences matched exactly.
- All 4 first generated tokens matched.
- The remaining request first diverged at generated token index 1, after which
  autoregressive feedback amplified the difference.

The workload uses random token IDs, so this observation does not by itself
classify the difference as an implementation defect. It does mean the result
cannot yet support an exact end-to-end numerical-equivalence claim.

## Pre-sampling logits diagnostic

The follow-up diagnostic forces both profiles to consume the same greedy token
history. This prevents autoregressive divergence from changing the input seen
by later steps. The raw result is stored in
`results/qwen3_moe_backend_logits_a800.json`.

```bash
/root/miniconda3/bin/python \
  scripts/diagnose_qwen3_moe_backend_logits.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --num-seqs 4 \
  --input-len 128 \
  --steps 4 \
  --top-k 5 \
  --max-model-len 512 \
  --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.5 \
  --seed 20260920 \
  --json-out \
  docs/kernel_notes/results/qwen3_moe_backend_logits_a800.json
```

Across 4 requests and 4 generation steps:

- 15 of 16 pre-sampling top-1 tokens matched (93.75%).
- All 4 prefill top-1 tokens matched.
- The only mismatch was decode step 1 for workload index 3, matching the
  original generated-token divergence.
- Global maximum absolute logit error was 0.7266 and mean absolute error was
  0.0491.

At the mismatch, tokens 16 and 17 were nearly tied:

| Profile | Top-1 | Top-1 logit | Runner-up | Runner-up logit | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| hybrid_best | 16 | 13.2969 | 17 | 13.2578 | 0.0391 |
| all_cutlass | 17 | 13.1562 | 16 | 13.1016 | 0.0547 |

The hybrid-selected token remained rank 2 in all-CUTLASS. This is consistent
with a near-tie being reversed by accumulated numerical differences, rather
than evidence of an unrelated token-index or scheduler-history error. The
mismatch-row maximum and mean absolute errors were 0.7266 and 0.1248,
respectively, so exact numerical equivalence is still not established.

The next isolation should run the other two cells of the 2x2 backend matrix:
Flash decode with CUTLASS dense W4A16, and CUTLASS decode with Triton dense
W4A16. That will separate projection/KV-cache differences from the paged
decode-attention difference before implementing a phase-aware policy.

## Conclusion and next measurement

A single global all-CUTLASS policy is not the current optimum. The evidence
suggests a phase-aware composition:

- retain the faster CUTLASS path for larger-M prefill projections;
- retain FlashAttention plus Triton dense W4A16 for small-M decode;
- keep the existing CUTLASS norm, KV write, Router, Dispatch, expert, and
  Combine stages.

Before promoting that policy, repeat each profile at least three times and
cover batch sizes 1, 4, and 16 with short and long contexts. The external
throughput baseline remains upstream vLLM GPTQ-Marlin on the same checkpoint,
GPU, prompt set, and output lengths.
