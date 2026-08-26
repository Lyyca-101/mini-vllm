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

The follow-up diagnostic runs all four cells of the decode-attention x
dense-W4A16 matrix. Every profile consumes the same greedy token history
selected by `flash_triton`, so autoregressive divergence cannot change later
inputs. The raw result is stored in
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

The profiles keep CUTLASS KV-cache write, RMSNorm, and Q/K norm + RoPE
fixed. Only decode attention and dense W4A16 change. Relative to the
`flash_triton` reference:

| Profile | Decode attention | Dense W4A16 | Top-1 matches | Max abs error | Mean abs error |
| --- | --- | --- | ---: | ---: | ---: |
| `flash_cutlass` | Flash | CUTLASS | 15/16 | 0.7368 | 0.06067 |
| `cutlass_triton` | CUTLASS | Triton | 16/16 | 0.1953 | 0.00866 |
| `cutlass_cutlass` | CUTLASS | CUTLASS | 15/16 | 0.7266 | 0.04913 |

Comparing each axis while holding the other backend fixed gives the same
attribution:

| Changed axis | Fixed backend | Top-1 matches | Max abs error | Mean abs error |
| --- | --- | ---: | ---: | ---: |
| Flash -> CUTLASS decode attention | Triton W4A16 | 16/16 | 0.1953 | 0.00866 |
| Flash -> CUTLASS decode attention | CUTLASS W4A16 | 16/16 | 0.5678 | 0.01631 |
| Triton -> CUTLASS dense W4A16 | Flash attention | 15/16 | 0.7368 | 0.06067 |
| Triton -> CUTLASS dense W4A16 | CUTLASS attention | 15/16 | 0.7188 | 0.04706 |

Both dense-W4A16 substitutions reproduce the same mismatch at decode step 1
for workload index 3. Both attention-only substitutions preserve all 16 top-1
tokens. The mismatch remains a near tie:

| Profile | Top-1 | Top-1 logit | Runner-up | Runner-up logit | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| `flash_triton` | 16 | 13.2969 | 17 | 13.2578 | 0.0391 |
| `cutlass_cutlass` | 17 | 13.1562 | 16 | 13.1016 | 0.0547 |

The reference-selected token remains rank 2 in the CUTLASS-W4A16 profiles. The
controlled matrix therefore localizes this token flip to accumulated dense
W4A16 numerical differences; it does not implicate paged decode attention or
scheduler history. This result still does not establish exact numerical
equivalence. The completed
projection and 48-layer follow-up is documented in
`qwen3_moe_dense_w4a16_accuracy.md`. All 21 standalone real-weight projection
cases pass the existing tolerance. The first discontinuity instead occurs at
the layer-0 MoE top-8/top-9 routing boundary, where a 0.001953125 margin is
rounded into a tie and changes one selected expert set.

## Conclusion and next measurement

A single global all-CUTLASS policy is not the current optimum. The numerical
matrix identifies CUTLASS dense W4A16 as the source of the observed top-1
flip, while both controlled decode-attention substitutions retain 16/16 top-1
agreement. The existing endpoint performance A/B changes both axes at once, so
it cannot yet attribute the 19.3% TPOT increase to either kernel.

Proceed in this order. The first item is now implemented by the layer
accumulation diagnostic with explicit, configurable route-set, layer-output,
and final-logit thresholds:

1. Extend the end-to-end benchmark to the same 2x2 matrix and repeat each
   profile at least three times for batch sizes 1, 4, and 16 with short and
   long contexts.
2. Run semantic prompts and a small perplexity or teacher-forced
   log-likelihood set, then select a phase-aware backend from quality and
   per-axis performance evidence.
3. Compare the selected mini-vLLM composition with upstream vLLM GPTQ-Marlin
   on the same checkpoint, GPU, prompts, and output lengths.

The first 2x2 pilot is now complete in
`qwen3_moe_backend_2x2_pilot.md`. It attributes the prefill gain and decode
regression to the dense W4A16 axis: CUTLASS is preferred for larger-M prefill,
while Triton remains preferred for small-M decode. Decode attention stays on
Flash until a broader shape matrix shows a reliable CUTLASS advantage.
