# Qwen3-MoE CuTe combine V0

## 实现与正确性

V0 固定 Qwen3-30B-A3B workload：`H=2048`、128 experts、top-k=8、FP16
expert output、FP32 router weight。一个 CTA 处理一个原 token，256 threads
各自负责 8 个 hidden elements，直接循环读取对应的 8 个 dispatched rows，以
FP32 累加并输出 FP16。

与 PyTorch FP32 combine oracle 对比，CUDA correctness cases 覆盖 T=1、17、128
及 uniform/skewed routing。随机 expert output 的最大绝对误差为 0.000948；正式
benchmark 的 identity-expert round trip 最大绝对误差为 0.000000954。

## 环境与测量方法

- benchmark commit base：`84663b025217f7c3d4cb668a005b20432f88be37`
- benchmark worktree：dirty（本次 MoE 实现尚未提交）
- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- 编译目标：SM80，`-O3`
- warmup：20
- samples：100 CUDA Event measurements

输入生成、输入校验、correctness comparison 和首次 JIT 编译均在计时区间外。
PyTorch reference 的计时保留其 argsort/gather、allocation 和算子 launch，但不含
公开接口中基于 `.item()` 的输入校验。CuTe 时间是一次 extension 调用，包含输出
allocation 和 kernel launch。

复现命令：

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_dispatch.py \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_combine_v0_a800.json
```

## A800 P50 结果

| Tokens | Routing | Dispatch ref (ms) | Combine ref (ms) | CuTe combine (ms) | Combine speedup |
|---:|---|---:|---:|---:|---:|
| 128 | uniform | 0.275456 | 0.079872 | 0.018432 | 4.33x |
| 128 | skewed | 0.274432 | 0.078848 | 0.018432 | 4.28x |
| 512 | uniform | 0.335872 | 0.254976 | 0.019456 | 13.11x |
| 512 | skewed | 0.331776 | 0.252928 | 0.018432 | 13.72x |
| 2048 | uniform | 0.660480 | 0.883712 | 0.067584 | 13.08x |
| 2048 | skewed | 0.659456 | 0.883712 | 0.064512 | 13.70x |
| 4096 | uniform | 1.084416 | 1.722368 | 0.120832 | 14.25x |
| 4096 | skewed | 1.092608 | 1.724416 | 0.115712 | 14.90x |

原始结果保存在 `results/moe_combine_v0_a800.json`，其中含 avg/P50/P90/P99、
token throughput、误差、软件版本和 git 状态。

## 结论与限制

V0 已消除 PyTorch reference 的 `[T, 8, 2048]` FP32 gather 中间量。在
T>=512 时，CuTe combine 相对 reference 的 P50 加速稳定在 13.1x--14.9x；
uniform/skewed 结果接近，符合 combine 已拿到 `route_positions`、不参与 expert
分桶的设计。

这不是端到端 MoE 层加速：结果不含 router logits、dispatch、expert grouped
GEMM 或跨设备通信。平台禁止 NCU performance counter，因此当前不能用 DRAM、
L2、occupancy 或 stall 指标正式判定 memory-bound；`bandwidth_gb_per_s` 保持
`null`。

下一步优先实现 dispatch V0，并拆分测量：

1. 128-expert histogram。
2. 129-entry offsets prefix sum。
3. stable route metadata 与 8 倍 hidden-state scatter。

combine 后续只在 dispatch/grouped GEMM 接通后再评估 half2/vectorized load、输出
复用或融合；当前不在缺少端到端证据时继续局部微调。
