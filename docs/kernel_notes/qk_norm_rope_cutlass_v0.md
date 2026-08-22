# Q/K RMSNorm + RoPE CuTe V0

## 目标与输入

该算子对应 Qwen3 attention 中 QKV projection 之后的：

1. query RMSNorm；
2. key RMSNorm；
3. query/key rotate-half RoPE。

workload 固定为 FP16、`Hq=32,Hkv=4,D=128`。Q/K 从宽度 5120 的 QKV
输出切分得到；`T>1` 时 token stride 为 5120，不要求先 materialize 为连续
tensor。输出 Q/K 连续。

V0 使用一个 128-thread CTA 处理一个 Q 或 K head row。CTA 内进行 FP32 RMS
reduction，将 normalized value 以 FP16 乘 norm weight 后暂存 shared memory，
再以 FP32 cos/sin 完成 rotate-half 并输出 FP16。

## 平台与命令

- GPU：NVIDIA A800 80GB PCIe
- driver：590.48.01
- PyTorch：2.5.1+cu124
- CUDA toolkit/compiler：12.4
- CUTLASS：`/root/CUTLASS`
- 基准 commit：`884d488`，运行时 worktree dirty（包含本次 V0）

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_qk_norm_rope.py \
  --tokens 1 4 16 128 512 2048 \
  --phase compiled cutlass_norm cutlass_fused \
  --warmup-iters 50 \
  --bench-iters 200 \
  --json-out docs/kernel_notes/results/qk_norm_rope_v0_a800.json
```

输入生成、首次 JIT/`torch.compile`、公开输入校验和 correctness comparison
均在计时区间外。延迟使用 CUDA Event；表中采用 P50。

## 结果

| T | compiled (ms) | CuTe norm + RoPE (ms) | fused V0 (ms) | V0 / 当前最佳加速 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.188416 | 0.116736 | 0.021504 | 5.43x |
| 4 | 0.195584 | 0.144384 | 0.021504 | 6.71x |
| 16 | 0.190464 | 0.145408 | 0.021504 | 6.76x |
| 128 | 0.191488 | 0.145408 | 0.021504 | 6.76x |
| 512 | 0.192000 | 0.144384 | 0.030720 | 4.70x |
| 2048 | 0.215040 | 0.191488 | 0.104448 | 1.83x |

V0 对 reference 的最大绝对误差为 `0.00390625`；各 shape 的 mean absolute
error 不超过 `2.65e-8`。CUDA correctness tests 额外覆盖 `T=1,17,128`，以及
真实 QKV split view、连续输出和输入错误。

## 结论

V0 在所有测试 shape 上均优于当前最佳未融合路径。`T<=128` 的 P50 基本固定在
0.022 ms，说明该区间主要受单次 launch 和少量 CTA 调度影响；融合消除了两次
Q/K materialize、两个独立 RMSNorm launch 以及 RoPE 中间 tensor 流量。`T=2048`
时收益缩小到 1.83x，算子开始随总 head row 数增长。

当前平台无法使用 NCU hardware counters，因此不能用 DRAM throughput、L2 hit
rate 或 warp stall 数据正式分类。基于延迟随 T 的变化，`T<=128` 为 launch-bound
是推断；`T=2048` 的瓶颈仍需在有 profiling 权限的平台确认。

显式实验 backend、eager correctness 和 CUDA Graph capture/replay 已完成，见
`docs/kernel_notes/qk_norm_rope_backend_integration.md`。当前缺少受支持的 dense
Qwen3 FP16 checkpoint，端到端 A/B 尚未运行。若继续做 kernel 优化，优先评估每 CTA 处理多个 head row，降低大 T 下的
CTA 调度与重复 cache 读取成本。
