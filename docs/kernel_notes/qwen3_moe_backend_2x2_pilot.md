# Qwen3-MoE backend 2x2 performance pilot

## Status

This pilot attributes the previously observed all-CUTLASS TTFT improvement
and decode regression to one of two changed axes:

- paged decode attention: FlashAttention or CUTLASS
- dense W4A16 projections: Triton or CUTLASS

It is a direction-finding measurement at one workload, not a general
performance claim. The raw results for all 12 isolated mini-vLLM runs are
embedded in `results/qwen3_moe_backend_2x2_pilot_a800.json`.

## Environment and workload

- GPU: NVIDIA A800 80GB PCIe
- Driver: 590.48.01
- PyTorch: 2.5.1+cu124
- CUDA runtime reported by PyTorch: 12.4
- Git base commit recorded by the runner: `c4eff5a`
- Checkpoint: `/opt/models/Qwen3-30B-A3B-GPTQ-Int4`
- Sequences: 4
- Prompt length: 128 tokens per sequence
- Output length: 16 tokens per sequence
- Eager execution with synchronized step timing
- Repetitions: 3 per profile
- Warmup: 4 sequences, 16 prompt tokens, 2 generated tokens
- Fixed backends: CUTLASS KV-cache write, RMSNorm, Q/K norm + RoPE
- Environment override: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`

The runner rotates profile order between repetitions to reduce ordering bias.

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /root/miniconda3/bin/python scripts/benchmark_qwen3_moe_backend_matrix.py /opt/models/Qwen3-30B-A3B-GPTQ-Int4 --num-seqs 4 --input-len 128 --output-len 16 --repeats 3 --max-model-len 512 --max-num-batched-tokens 512 --gpu-memory-utilization 0.5 --temperature 0.00001 --seed 20260920 --json-out docs/kernel_notes/results/qwen3_moe_backend_2x2_pilot_a800.json
```

## Profile medians

| Profile | Attention | W4A16 | TTFT (ms) | TPOT (ms) | Decode step p50 (ms) | Output token/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `flash_triton` | Flash | Triton | 595.067 | 188.773 | 188.022 | 18.676 |
| `flash_cutlass` | Flash | CUTLASS | 396.254 | 223.688 | 223.404 | 17.066 |
| `cutlass_triton` | CUTLASS | Triton | 600.823 | 184.581 | 183.227 | 18.900 |
| `cutlass_cutlass` | CUTLASS | CUTLASS | 412.268 | 233.030 | 232.128 | 16.377 |

All four profiles have the same median peak allocation
(`41,970,864,640` bytes) and reservation (`42,014,343,168` bytes).

## Axis attribution

Speedup greater than 1 favors the candidate backend.

| Changed axis | Fixed axis | TTFT speedup | TPOT speedup | Decode-step speedup | Output-throughput speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| Triton -> CUTLASS W4A16 | Flash attention | 1.501x | 0.837x | 0.837x | 0.908x |
| Triton -> CUTLASS W4A16 | CUTLASS attention | 1.477x | 0.796x | 0.789x | 0.869x |
| Flash -> CUTLASS attention | Triton W4A16 | 0.990x | 1.023x | 1.029x | 1.012x |
| Flash -> CUTLASS attention | CUTLASS W4A16 | 1.002x | 0.960x | 0.970x | 0.960x |
| Reference -> all CUTLASS | both axes | 1.443x | 0.810x | 0.812x | 0.879x |

The paired W4A16 result is directionally stable in every repetition:

- With Flash attention, TTFT speedup is `1.335–1.508x` while TPOT speedup is
  `0.761–0.854x`.
- With CUTLASS attention, TTFT speedup is `1.457–1.487x` while TPOT speedup
  is `0.758–0.809x`.
- The all-CUTLASS output-throughput result is `0.871–0.881x` across the
  three paired repetitions.

The attention-only effects are small and cross 1.0 across repetitions. They
are not strong enough to support an attention backend change at this shape.

## Numerical observation

Both attention-only profiles match the reference completion tokens for all
12 requests across three repetitions. Each CUTLASS-W4A16 profile matches 9 of
12 requests. This reproduces the already isolated near-tie behavior and is not
used as the performance acceptance gate; the fixed semantic teacher-forced
suite is the model-level numerical guardrail.

## Decision

The dense W4A16 backend is the source of both the prefill gain and decode
regression. A global W4A16 backend policy cannot retain both benefits.

Proceed with a phase- or small-M-aware W4A16 policy:

- use CUTLASS for larger-M prefill projections
- use Triton for small-M decode projections
- retain FlashAttention as the decode-attention default for now

Before expanding the full matrix to more batch sizes and context lengths,
microbenchmark or directly validate the W4A16 switching threshold, then run
the selected `auto` policy end to end against `flash_triton`.
