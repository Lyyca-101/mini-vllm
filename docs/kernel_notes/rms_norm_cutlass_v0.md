# Qwen3 RMSNorm CuTe CUDA V0

## 实现范围

V0 固定 Qwen3 Decoder Block 的两个真实宽度：hidden RMSNorm 使用 `H=2048`，
Q/K RMSNorm 使用 `H=128`。当前仅支持连续 FP16 tensor，保持以下数值契约：

- residual add、平方和和 reciprocal RMS 使用 FP32。
- normalized value 先舍入到 FP16，再与 FP16 weight 相乘。
- fused 路径返回 FP16 normalized output 和 FP16 residual sum；输入不原地修改。
- `eps` 必须是有限正数，正式测试使用 Qwen3 默认值 `1e-6`。

每个 logical row 由一个 CTA 处理。`H=128` 使用 128 threads，`H=2048` 使用
256 threads；线程将自己的 FP32 元素保存在寄存器中，warp shuffle 加少量 shared
memory 完成 CTA reduction。CuTe tensor/layout 描述 row-major 输入、weight 和输出。

## 环境与方法

- benchmark base commit：`fffecd2eb72e5d08c1d71b0b66d427edb676b455`
- benchmark worktree：dirty（V0、测试、benchmark 和本文档尚未提交）
- GPU：NVIDIA A800 80GB PCIe
- driver：590.48.01
- PyTorch：2.5.1+cu124
- CUDA toolkit/runtime：12.4（nvcc 12.4.131）
- target：SM80
- warmup：50
- samples：200 CUDA Event measurements

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_rms_norm.py \
  --tokens 1 4 16 128 512 2048 \
  --hidden-size 128 2048 \
  --phase compiled_rms compiled_add_rms cutlass_rms cutlass_add_rms \
  --warmup-iters 50 \
  --bench-iters 200 \
  --json-out docs/kernel_notes/results/rms_norm_cutlass_v0_a800.json
```

首次 JIT 编译、输入生成和 correctness comparison 不计时。CUDA Event 区间包含
Torch extension 调用、C++ contract checks、输出 allocation 和 kernel launch。

## A800 P50

单位为 ms；加速比使用同次运行的 `torch.compile / V0`。

| Tokens | H | compiled RMS | V0 RMS | RMS speedup | compiled add+RMS | V0 add+RMS | add speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.060416 | 0.020480 | 2.95x | 0.061440 | 0.022528 | 2.73x |
| 1 | 2048 | 0.058368 | 0.020480 | 2.85x | 0.060416 | 0.022528 | 2.68x |
| 4 | 128 | 0.064512 | 0.020480 | 3.15x | 0.067584 | 0.022528 | 3.00x |
| 4 | 2048 | 0.066560 | 0.020480 | 3.25x | 0.067584 | 0.022528 | 3.00x |
| 16 | 128 | 0.063488 | 0.021504 | 2.95x | 0.066560 | 0.023552 | 2.83x |
| 16 | 2048 | 0.064512 | 0.020480 | 3.15x | 0.066560 | 0.022528 | 2.95x |
| 128 | 128 | 0.063488 | 0.020480 | 3.10x | 0.066560 | 0.022528 | 2.95x |
| 128 | 2048 | 0.064512 | 0.019456 | 3.32x | 0.066560 | 0.022528 | 2.95x |
| 512 | 128 | 0.065536 | 0.020480 | 3.20x | 0.067584 | 0.022528 | 3.00x |
| 512 | 2048 | 0.063488 | 0.020480 | 3.10x | 0.067584 | 0.022528 | 3.00x |
| 2048 | 128 | 0.064512 | 0.019456 | 3.32x | 0.067584 | 0.021504 | 3.14x |
| 2048 | 2048 | 0.065536 | 0.021504 | 3.05x | 0.068608 | 0.033792 | 2.03x |

原始 48 条结构化结果保存在
`docs/kernel_notes/results/rms_norm_cutlass_v0_a800.json`。V0 相对独立 FP32
oracle 的最大绝对误差为 `0.00390625`，最大 mean absolute error 为
`4.76837e-7`；fused residual 输出 bitwise 一致。

## 静态资源

`cuobjdump --dump-resource-usage` 的 SM80 cubin 结果：

| Kernel | Registers/thread | Shared bytes | Local bytes |
|---|---:|---:|---:|
| RMS H=128 | 16 | 20 | 0 |
| add+RMS H=128 | 19 | 20 | 0 |
| RMS H=2048 | 25 | 36 | 0 |
| add+RMS H=2048 | 29 | 36 | 0 |

当前 AutoDL 容器仍因 `ERR_NVGPUCTRPERM` 无法读取 NCU hardware counters，因而
没有伪造 achieved occupancy、DRAM throughput、L2 hit rate 或 warp stall 数据。

## 结论

### 已测事实

- V0 RMSNorm 在全部 12 个 shape 上比 compiled baseline 快 `2.85--3.32x`。
- V0 fused add+RMSNorm 快 `2.03--3.14x`。
- 除 `T=2048,H=2048` fused case 外，V0 P50 基本位于
  `0.019456--0.023552 ms`；该最大 fused case 为 `0.033792 ms`。
- 21 项 reference、CLI/schema 和 CUDA correctness tests 全部通过。
- 四个模板实例均无 local memory，静态结果未显示 register spill。

### 推断与下一步

大多数 shape 的延迟曲线近似平坦，结合单次 extension/kernel launch，V0 很可能仍
以 launch/dispatch overhead 为主；`T=2048,H=2048` fused case 的工作集增大后
延迟上升，可能开始受到显存流量影响。由于缺少 NCU counters，这两项仅是基于延迟
曲线的推断，不能作为正式的 hardware-bound 分类。

V0 已达到独立 kernel 的 correctness 和性能收尾标准。下一步不继续微调 RMSNorm，
而是先接入 Decoder Block 的显式 experimental backend，做逐层/端到端精度与性能
验证；BF16 和更通用 hidden size 留到真实 workload 需要时再扩展。
