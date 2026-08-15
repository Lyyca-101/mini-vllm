# Qwen3-MoE stable CuTe dispatch V0

## 契约与实现

V0 固定 Qwen3-30B-A3B routing shape：`H=2048`、128 experts、top-k=8、
FP16 hidden states 和 FP32 router weights。输出顺序与 PyTorch
`argsort(stable=True)` reference 一致。

pipeline 分为：

1. 每 256 assignments 一个 CTA，在 shared memory 构造 128-expert histogram。
2. 一个 128-thread CTA 扫描 expert totals，同时生成 expert offsets 和每个
   assignment block 的 expert-local offsets。
3. 每个 assignment block 计算稳定的 route position；随后每个 assignment 一个
   CTA，以 256 次 16-byte load/store 复制一行 2048-element FP16 hidden state。

这避免了 global atomic scatter 的非确定顺序。metadata 和 offsets 使用 INT32；
当前最大 assignment 数 32768，不存在 INT32 overflow。

## 正确性

CUDA tests 覆盖 T=1、32、33、128，以及 uniform/skewed routing。T=32 恰好为
256 assignments，T=33 覆盖 partial assignment block。以下输出均与 stable
reference 完全一致：

- dispatched hidden states
- sorted expert ids/router weights
- token/route indices
- route positions
- expert offsets

完整 benchmark 的 8 个 case 最大/平均误差均为 0。

## 环境与方法

- benchmark commit base：`0a6efebdadbe3d2524ca935576c55707cc2a8288`
- benchmark worktree：dirty（dispatch V0 尚未提交）
- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- 编译目标：SM80，`-O3`
- warmup：20
- samples：100 CUDA Event measurements

输入校验、correctness comparison 和首次 JIT 编译均在计时区间外。各阶段时间
包含对应输出 allocation 和 pybind extension 调用；`cutlass_scatter` 包含 route
position 与 hidden scatter 两个 kernel。full dispatch 包含三个阶段及其中间量。

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_dispatch.py \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_dispatch_v0_a800.json
```

## A800 P50 结果

| Tokens | Routing | PyTorch dispatch (ms) | Histogram (ms) | Prefix (ms) | Scatter (ms) | CuTe dispatch (ms) | Speedup |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | uniform | 0.287744 | 0.019456 | 0.021504 | 0.029696 | 0.054272 | 5.30x |
| 128 | skewed | 0.287744 | 0.019456 | 0.021504 | 0.029696 | 0.055296 | 5.20x |
| 512 | uniform | 0.343040 | 0.018432 | 0.021504 | 0.030720 | 0.055296 | 6.20x |
| 512 | skewed | 0.338944 | 0.019456 | 0.021504 | 0.030720 | 0.055296 | 6.13x |
| 2048 | uniform | 0.665600 | 0.019456 | 0.021504 | 0.072704 | 0.092160 | 7.22x |
| 2048 | skewed | 0.679936 | 0.019456 | 0.026624 | 0.084480 | 0.107008 | 6.35x |
| 4096 | uniform | 1.097728 | 0.019456 | 0.022528 | 0.124928 | 0.147456 | 7.44x |
| 4096 | skewed | 1.104384 | 0.019456 | 0.022528 | 0.121856 | 0.143360 | 7.70x |

各阶段独立测量，因 allocator reuse 和 launch overlap，不能把三个 P50 机械相加
作为 full-dispatch P50。原始 56 条结果保存在
`results/moe_dispatch_v0_a800.json`。

## 工作负载影响与结论

将同一份 JSON 中的 dispatch 与 combine P50 相加，PyTorch reference 到 CuTe V0
的 routing data-movement 总延迟变化为：

| Tokens | Uniform | Skewed |
|---:|---:|---:|
| 128 | 0.368640 -> 0.073728 ms (5.00x) | 0.368640 -> 0.074752 ms (4.93x) |
| 512 | 0.596992 -> 0.074752 ms (7.99x) | 0.593920 -> 0.074752 ms (7.95x) |
| 2048 | 1.549312 -> 0.159744 ms (9.70x) | 1.565696 -> 0.172544 ms (9.07x) |
| 4096 | 2.820096 -> 0.270336 ms (10.43x) | 2.825216 -> 0.259072 ms (10.91x) |

这仍不含 router logits、expert grouped GEMM 或跨设备通信，不代表完整 MoE layer
speedup。T<=512 时 full latency 几乎不随 assignments 增长，当前归类为
launch/dispatch-bound；T>=2048 时 scatter 占主导，归类为 scatter-bound。平台禁止
NCU performance counters，因此不能进一步正式判定 scatter 是 DRAM-bound、L2-
bound 还是受 occupancy 限制，`bandwidth_gb_per_s` 保持 `null`。

FP16 expert grouped GEMM V0 已接通，结果见 `moe_grouped_gemm_cutlass_v0.md`。
dispatch/combine V0 继续作为独立可复现基线保留；完整 SwiGLU/GPTQ expert block
接通后再评估融合或进一步局部优化。
