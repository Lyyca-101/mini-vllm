# Qwen3-MoE CUTLASS grouped GEMM V0

## 范围

V0 对应真实 Qwen3-30B-A3B checkpoint 中一次 expert `gate_proj` 或 `up_proj`：

```text
A_e: [M_e, 2048]
B_e: [2048, 768]
C_e: [M_e, 768]
sum(M_e) = original_tokens * top_k
experts = 128, top_k = 8, dtype = FP16
```

checkpoint 分别保存 gate/up GPTQ weights；本阶段使用 FP16 GEMM weights，目的是
先固定动态 expert grouping、device scheduling 和不均衡 `M_e` 的性能边界。它不
代表完整 SwiGLU，也不代表最终 W4A16 expert kernel。

## 实现

- CUTLASS SM80 tensor-op `GemmGrouped`，device-only scheduler。
- threadblock shape `64x128x32`，warp shape `32x64x32`，4 stages。
- FP16 A/B/output，FP32 accumulator。
- GPU metadata kernel 从 INT32 expert offsets 构造 128 个 problem sizes、A/B/C/D
  pointers 和 leading dimensions。
- 无 expert offsets D2H copy；公开接口的校验同步位于 benchmark 计时区间外。

PyTorch baseline 对每个 expert 执行一个 matmul，最后 concatenate，保留 Python
launch gap 和 empty-expert 行为。

## 正确性

CPU reference tests 覆盖空 expert、非均匀 offsets 和非法 offsets。CUDA test 使用
真实 `E=128,K=2048,N=768` 与 skewed routing；CUTLASS 对 per-expert PyTorch
reference 的随机 case 最大绝对误差为 0.001953。

完整 benchmark 8 个 case 的最大绝对误差不超过 0.003906，使用
`rtol=2e-2, atol=2e-2`。

## 环境与复现

- benchmark commit base：`c617629cfa2c718b3ecf6e0ada86418642bbd3ec`
- benchmark worktree：dirty（grouped GEMM V0 尚未提交）
- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- CUTLASS target：SM80，`-O3`
- warmup：20
- samples：100 CUDA Event measurements

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_grouped_gemm.py \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_grouped_gemm_v0_a800.json
```

## A800 P50

| Tokens | Routing | Active experts | Expert token range | Per-expert (ms) | CUTLASS (ms) | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 128 | uniform | 128 | 1--15 | 2.209792 | 0.256000 | 8.63x |
| 128 | skewed | 115 | 1--64 | 1.980416 | 0.252928 | 7.83x |
| 512 | uniform | 128 | 18--43 | 2.252800 | 0.275456 | 8.18x |
| 512 | skewed | 128 | 2--261 | 2.166272 | 0.304128 | 7.12x |
| 2048 | uniform | 128 | 100--159 | 1.966080 | 0.481792 | 4.08x |
| 2048 | skewed | 128 | 21--1001 | 2.244096 | 0.470016 | 4.77x |
| 4096 | uniform | 128 | 218--292 | 1.926144 | 0.912896 | 2.11x |
| 4096 | skewed | 128 | 51--1993 | 2.069504 | 0.811008 | 2.55x |

CUTLASS average throughput 从 T=128 的约 12.6 TFLOPS 增长到 T=4096 的
119--130 TFLOPS。原始 avg/P50/P90/P99、TFLOPS、expert ranges 和误差保存在
`results/moe_grouped_gemm_v0_a800.json`。

## 结论

per-expert baseline 的 P50 在 1.9--2.3 ms 内近似固定，说明 128 次 Python/kernel
launch 在小 `M_e` 场景占主导。CUTLASS grouped launch 对 T=128 提供 7.8--8.6x
加速；随每 expert GEMM 变大，baseline 的单 GEMM 利用率提升，加速收窄到
2.1--2.6x。

skewed routing 的影响不是单调的：T=512 时大 token range 带来较差的 grouped
平衡；T>=2048 时 hot experts 形成更高效的大 GEMM，反而略快于 uniform。该判断
来自 workload/latency 曲线，不等同于硬件 counter 结论。

NCU performance counters 仍不可用，因此不能正式区分 tensor-core compute、
L2/DRAM 或 grouped scheduler stall。现有证据支持：小 case 为 scheduling/launch-
bound，较大 case 的 tensor-core utilization 明显提高。

下一步是把同一 grouped scheduling contract 扩展到真实 GPTQ INT4 expert
weights，分别覆盖 gate/up `[2048,768]` 和 down `[768,2048]`；之后才能构成
完整 SwiGLU expert compute，并与 dispatch/combine 合并评估。
