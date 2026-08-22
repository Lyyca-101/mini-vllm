# Qwen3-MoE gate/up + SwiGLU fusion experiments on A800

## Scope

This note evaluates whether the two grouped W4A16 gate/up projections and the
following SwiGLU can be fused without changing the Qwen3-MoE numerical
contract. Neither experiment replaces the default expert-compute path.

The comparison uses the same benchmark process, workload tensors, warmup, CUDA
events, and output oracle for every phase. Reported values below are P50 CUDA
latencies.

## Environment

- GPU: NVIDIA A800 80GB PCIe
- Driver: 590.48.01
- PyTorch: 2.5.1+cu124
- CUDA runtime/toolkit: 12.4 / 12.4.131
- Baseline commit: `06fc34840097173bce4c6aee87bbcbdb508176e8`
- Dtype: FP16 activations/scales, packed GPTQ INT4 weights, FP32 MMA
  accumulation, FP16 SwiGLU output
- Shape: E=128, H=2048, I=768, top-k=8, group-size=128
- Timing: 50 warmup iterations and 200 measured iterations per case

Nsight Compute counters were unavailable on this platform because performance
counter access requires privileges not granted to the container. The resource
and performance explanations below are therefore hypotheses supported by the
kernel configuration and controlled A/B latency results, not hardware-counter
measurements.

## Baseline

The baseline launches gate and up through the existing 48 KiB shared-memory V3
grouped GEMM independently, then launches the vectorized SwiGLU kernel. Each
grouped GEMM also launches its own expert-tile metadata kernel.

Command:

```bash
env CUTLASS_HOME=/root/CUTLASS TORCH_CUDA_ARCH_LIST=8.0 OMP_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_expert_compute.py \
  --tokens 128 512 2048 4096 --routing uniform skewed \
  --phase gate_up_swiglu --warmup-iters 50 --bench-iters 200 \
  --json-out \
  docs/kernel_notes/results/moe_gate_up_swiglu_baseline_a800.json
```

## V0: in-CTA gate/up + SwiGLU fusion

V0 assigns one CTA to a `[64, 128]` output tile. It computes the full gate tile,
stores its FP32 accumulator in shared memory, reuses the MMA accumulator and
staging buffers for up, and writes FP16 SwiGLU directly. This reduces five CUDA
kernel launches to two and removes the two FP32 global intermediate tensors.

The cost is an increase from 48 KiB to 80 KiB shared memory per CTA and a second
activation load for the up projection inside the same CTA.

| Case | Baseline ms | V0 ms | Baseline / V0 |
| --- | ---: | ---: | ---: |
| T128 uniform | 1.911808 | 1.936896 | 0.9870x |
| T128 skewed | 1.619968 | 1.910784 | 0.8478x |
| T512 uniform | 1.940480 | 1.942528 | 0.9989x |
| T512 skewed | 2.245632 | 2.407424 | 0.9328x |
| T2048 uniform | 3.879936 | 4.279296 | 0.9067x |
| T2048 skewed | 3.852288 | 4.228096 | 0.9111x |
| T4096 uniform | 6.962176 | 7.481344 | 0.9306x |
| T4096 skewed | 6.978560 | 7.580672 | 0.9206x |

V0 regresses every case. The likely cause is lower CTA residency from the
80 KiB shared-memory footprint, combined with repeated activation traffic. The
saved launch and global-intermediate costs are not large enough to compensate.

The same benchmark also measured the complete gate/up/SwiGLU/down chain. Its
baseline/V0 ratios range from 0.8901x to 0.9982x, so the regression remains
visible at expert-chain scope.

Raw result:
`docs/kernel_notes/results/moe_gate_up_swiglu_fused_v0_a800.json`.

## V1: staged launch with shared metadata

V1 keeps the existing 48 KiB V3 GEMM and both FP32 global intermediates. A
single C++/CUDA entry point builds expert-tile metadata once, launches gate and
up with the shared metadata, and then launches SwiGLU. This removes one metadata
kernel and one metadata allocation without changing GEMM occupancy.

| Case | Baseline ms | V1 ms | Baseline / V1 |
| --- | ---: | ---: | ---: |
| T128 uniform | 1.911808 | 1.906688 | 1.0027x |
| T128 skewed | 1.619968 | 1.614848 | 1.0032x |
| T512 uniform | 1.940480 | 1.936384 | 1.0021x |
| T512 skewed | 2.245632 | 2.240512 | 1.0023x |
| T2048 uniform | 3.880960 | 3.875840 | 1.0013x |
| T2048 skewed | 3.854336 | 3.849216 | 1.0013x |
| T4096 uniform | 6.963200 | 6.959104 | 1.0006x |
| T4096 skewed | 6.978560 | 6.972416 | 1.0009x |

V1 is consistently faster, but only by 0.06% to 0.32%. That is below the
threshold for replacing the simpler default path and confirms that metadata
launch overhead is not a material bottleneck for these workloads.

Raw result:
`docs/kernel_notes/results/moe_gate_up_swiglu_staged_v1_a800.json`.

## Correctness

- Both variants use the same grouped W4A16 accumulation order as the existing
  V3 path.
- A sparse-expert boundary case with expert row counts 65 and 3 covers a
  partial tile and a row count crossing the 64-row tile boundary.
- V0 and V1 match the unfused FP16 SwiGLU output exactly in the targeted tests
  and benchmark correctness setup.
- The full V0 expert chain remains within the existing benchmark tolerance
  (`atol=0.1`, `rtol=0.05`) against the PyTorch/dequantized reference.

## Decision

- Reject V0 as a production optimization because it regresses all measured
  workloads.
- Do not promote V1 into the default path because its 0.06% to 0.32% gain is
  too small to justify another production execution path.
- Preserve the implementations and structured results as reproducible
  experiments. Further work should target the grouped GEMM itself or move to a
  different decoder-block operator instead of adding more gate/up fusion
  variants on SM80.
