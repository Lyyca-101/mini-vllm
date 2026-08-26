# Qwen3-MoE dense W4A16 numerical isolation

## Status

This note records a correctness investigation, not a kernel defect claim. It
follows the model-level 2x2 backend matrix that localized one exact-token
difference to the dense W4A16 axis. Raw A800 outputs are stored in:

- `results/qwen3_w4a16_projection_accuracy_a800.json`
- `results/qwen3_moe_dense_accumulation_a800.json`
- `results/qwen3_moe_dense_accumulation_semantic_logic_a800.json`
- `results/qwen3_moe_dense_accuracy_suite_a800.json`

The target checkpoint has routed experts only. Its config contains
`intermediate_size=6144`, but the validated layer manifest has no shared
expert tensors. The expert cases below therefore use routed expert 0
gate/up/down projections.

## Environment

- GPU: NVIDIA A800 80GB PCIe
- Driver: 590.48.01
- PyTorch: 2.5.1+cu124
- CUDA runtime reported by PyTorch: 12.4
- Git base commit: `8a23ff4`
- Checkpoint: `/opt/models/Qwen3-30B-A3B-GPTQ-Int4`
- Layer: 0 for standalone projection cases
- Activation dtype: FP16
- GPTQ: INT4, group size 128, `desc_act=false`

The results were generated from the dirty worktree containing the diagnostic
scripts described here.

## Standalone real-projection diagnostic

The first diagnostic loads real checkpoint weights and compares four paths:

1. FP32 dequantize-then-matmul with TF32 disabled.
2. PyTorch FP16 dequantized-weight matmul.
3. Fused Triton W4A16.
4. Fused CUTLASS W4A16.

It covers Q/K/V/O plus one routed expert gate/up/down projection at
`M=1,4,128`.

```bash
/root/miniconda3/bin/python \
  scripts/diagnose_qwen3_w4a16_projections.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --layer 0 \
  --expert 0 \
  --projection all \
  --m 1 4 128 \
  --seed 20260921 \
  --json-out \
  docs/kernel_notes/results/qwen3_w4a16_projection_accuracy_a800.json
```

Measured outcome:

- All 21 CUTLASS-versus-FP32 cases pass `rtol=0.02, atol=0.02`.
- CUTLASS versus Triton has zero row-argmax mismatches across 931 rows.
- Worst CUTLASS-versus-Triton maximum absolute error is `2.1172e-4`.
- Worst CUTLASS-versus-Triton relative L2 error is `6.2164e-6`.
- The largest fused-versus-FP32 error is on O projection, `M=128`:
  `0.0045500` for CUTLASS and `0.0045502` for Triton.

CUTLASS and Triton track each other much more closely than either tracks the
full-FP32 oracle. This rules out an obvious packed-layout, zero-point, scale,
or group-index defect in the tested CUTLASS kernel.

## Forty-eight-layer accumulation diagnostic

The second diagnostic reproduces synthetic workload index 3 from the
model-backend comparison and appends shared continuation token 220. The full
129-token sequence makes its last position correspond to the input of the
previous decode-step-1 comparison.

For each decoder layer it runs:

- Triton dense W4A16 on the propagated Triton hidden state.
- CUTLASS dense W4A16 on the same Triton hidden state for local isolation.
- CUTLASS dense W4A16 on the propagated CUTLASS hidden state.

Both paths use the same PyTorch causal-GQA attention core and the same CUTLASS
norm, router, dispatch, expert, and combine kernels. Layer weights are loaded
one layer at a time.

```bash
/root/miniconda3/bin/python \
  scripts/diagnose_qwen3_moe_dense_accumulation.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --input-len 128 \
  --num-seqs 4 \
  --workload-index 3 \
  --continuation 220 \
  --seed 20260920 \
  --json-out \
  docs/kernel_notes/results/qwen3_moe_dense_accumulation_a800.json
```

### First discontinuity

At layer 0, on an identical input:

- Block-output maximum absolute error is `0.0071716` and still passes the
  configured allclose threshold.
- Two of 129 token rows have non-identical ordered expert IDs.
- One token row changes the selected expert set.
- The first set change replaces expert 42 with expert 29.
- The Triton-path top-8/top-9 raw-logit margin is `0.001953125`.
- The CUTLASS-path stored logits are tied at that boundary, with zero margin.

The small continuous projection difference therefore crosses a discrete MoE
top-k boundary before the block-output tolerance fails.

### Accumulation

| Observation | Measured result |
| --- | ---: |
| First local router mismatch | Layer 0 |
| First propagated router mismatch | Layer 0 |
| First propagated block-output allclose failure | Layer 3 |
| First same-input local block-output allclose failure | Layer 10 |
| Local route-token mismatches summed over 48 layers | 44 |
| Propagated route-token mismatches summed over 48 layers | 1699 |
| Worst local block-output max error | 0.3301 |
| Worst propagated block-output max error | 6.7656 |

At the final position:

| Metric | Result |
| --- | ---: |
| Maximum absolute logit error | 0.6611 |
| Mean absolute logit error | 0.1194 |
| Relative L2 logit error | 0.06628 |
| Triton top-1 | token 17, logit 13.3438 |
| CUTLASS top-1 | token 16, logit 13.0547 |
| Exact top-1 equal | no |

This controlled causal-reference run flips the same near-tied token pair as
the mini-vLLM diagnostic, but in the opposite direction. That direction is not
expected to match because the controlled run replaces the production
Flash/paged attention path with one shared PyTorch attention core. The useful
result is the localization of the amplification mechanism, not the sign of the
final tie.

## Classification and decision

No standalone CUTLASS dense-W4A16 correctness bug was found. The observed
model-level exact-token divergence is caused by numerically sensitive MoE
routing:

```text
small legal GEMM difference
  -> top-8/top-9 router boundary crossing
  -> different expert set
  -> propagated hidden-state divergence
  -> final near-tied token flip
```

Changing the CUTLASS kernel merely to reproduce Triton's accumulation order is
not justified by these results and could discard the intended optimization.
Exact generated-token equality should remain a diagnostic signal, but should
not be the sole correctness gate for backend substitution.

## Initial model correctness gate

The accumulation diagnostic now makes that decision machine-readable. It
gates three complementary quantities while continuing to report exact top-1
agreement as diagnostic-only:

- Same-input selected-expert set overlap across all layers must be at least
  `0.999`. Top-k ordering differences do not count as different routes.
- The worst same-input layer block-output relative L2 error must be at most
  `0.005`.
- The propagated last-position logit relative L2 error must be at most `0.08`.

The local metrics isolate the dense W4A16 substitution before autoregressive
or route-selection feedback changes later inputs. The final logit metric then
limits the accumulated model-level effect. These are initial A800 guardrails,
not universal quality tolerances; all three thresholds are explicit CLI
options and must be revisited after semantic and teacher-forced evaluation.

### Independent semantic holdout

An 81-token Chinese logic prompt was then run without a forced continuation.
This also exercised the checkpoint tokenizer under Transformers 5.13.0, whose
`apply_chat_template(..., tokenize=True)` result is a `BatchEncoding`;
the diagnostic now reads its `input_ids` instead of iterating mapping keys.

The holdout did not pass the initial gate:

| Criterion | Observed | Threshold | Result |
| --- | ---: | ---: | --- |
| Selected-expert set overlap | 0.999743 | >= 0.999 | pass |
| Worst same-input block relative L2 | 0.003698 | <= 0.005 | pass |
| Final-position logit relative L2 | 0.086296 | <= 0.08 | **fail** |
| Exact final top-1 | token 334 on both paths | diagnostic-only | equal |

This is evidence that a final-logit threshold calibrated from one synthetic
sequence does not yet generalize. Do not simply relax it from `0.08`: first
run a fixed semantic/teacher-forced prompt set, inspect the distribution, and
tie the acceptance limit to downstream log-likelihood or perplexity impact.

### Fixed semantic and teacher-forced suite

A fixed manifest now covers five multilingual categories: logic, CUDA systems
reasoning, mathematics, factual caution, and constrained generation. Each case
runs in an isolated process through the same 48-layer diagnostic, while the
suite runner aggregates local kernel stability and teacher-forced NLL.

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python \
  scripts/evaluate_qwen3_moe_dense_accuracy.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --manifest benchmarks/quality_prompts/qwen3_moe_dense_accuracy.json \
  --seed 20260923 \
  --json-out \
  docs/kernel_notes/results/qwen3_moe_dense_accuracy_suite_a800.json
```

Measured outcome:

| Metric | Result |
| --- | ---: |
| Cases passing the old pointwise logit gate | 4/5 |
| Final top-1 matches | 5/5 |
| Teacher-forced target tokens | 275 |
| Minimum local route-set overlap | 0.999743 |
| Worst local block relative L2 | 0.003698 |
| Aggregate candidate minus reference NLL | +0.005849 |
| Aggregate CUTLASS / Triton perplexity | 1.005866x |
| Worst per-case CUTLASS / Triton perplexity | 1.031815x |
| Worst final-position logit relative L2 | 0.086296 |

The suite gate passes. It requires finite outputs, local route-set overlap of
at least `0.999`, local block relative L2 at most `0.005`, aggregate NLL
degradation at most `0.01`, and worst per-case perplexity ratio at most
`1.05`. Per-case final-position logit L2 and exact top-1 remain diagnostics.
These are still small-suite guardrails rather than a claim of benchmark-level
model quality, but they avoid calibrating acceptance from a single near-tied
token.

Next measurements should:

1. Complete the 2x2 end-to-end performance matrix before selecting a
   phase-aware backend.
2. Compare the selected composition with upstream vLLM GPTQ-Marlin under the
   same checkpoint and workload.
