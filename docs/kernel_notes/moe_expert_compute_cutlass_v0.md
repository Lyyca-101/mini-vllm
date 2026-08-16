# Qwen3-MoE CUTLASS/CuTe Expert Compute V0

## 范围与契约

V0 将已经验证的 grouped W4A16 gate、up 和 down projection 串成完整
Qwen3-30B-A3B expert MLP：

```text
hidden_states [sum(M_e), 2048] FP16
gate/up       [sum(M_e), 768]  FP32
SwiGLU        [sum(M_e), 768]  FP16
output        [sum(M_e), 2048] FP32
E=128, top_k=8, group_size=128
```

三组权重均采用 legacy GPTQ INT4 布局和 canonical `g_idx`
（`desc_act=false`）。当前完整路径包含四个计算阶段：

1. grouped gate W4A16；
2. grouped up W4A16；
3. vectorized CUDA SwiGLU，执行 `silu(gate) * up` 并转换为 FP16；
4. grouped down W4A16。

每次 grouped W4A16 都由一个 metadata kernel 和一个主 kernel 组成，因此
完整路径实际包含 7 次 CUDA launch。SwiGLU 是 elementwise CUDA kernel；
CUTLASS/CuTe 用于三个 GEMM 阶段。

## 正确性

PyTorch reference 逐 expert 反量化权重，以 FP32 执行 gate/up matmul，
随后按真实路径将 SwiGLU 中间值转为 FP16，再执行 FP32 down matmul。

Targeted CUDA test 覆盖 11 assignments、2 个 active experts 和大量空 expert：

- 完整 Expert Compute：max/mean absolute error =
  `0.002085 / 0.000253`，通过 `rtol=2e-2, atol=2e-2`。
- 独立 SwiGLU：max absolute error = `0.000488`，通过
  `rtol=2e-3, atol=2e-3`。

完整 8-case benchmark 在计时前分别校验 gate、up、SwiGLU、down、
逐 expert full 和 grouped full。Grouped full 的最大 mean absolute error 为
`0.005772`，全部 case 通过 `rtol=5e-2, atol=1e-1`。最大 absolute error
为 `0.143341`；它出现在较大输出幅值元素上，因此仍满足相对误差条件。

## 环境与复现

- benchmark base commit：`4ee1a678cd7db15091142a0edd1fad6c0a0ab19f`
- benchmark worktree：dirty（Expert Compute 实现、测试、结果和本文档尚未提交）
- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- CUTLASS/CuTe target：SM80，`-O3`
- warmup：20
- samples：100 CUDA Event measurements

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_expert_compute.py \
  --phase per_expert_full gate_up swiglu down full \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_expert_compute_v0_a800.json
```

原始 avg/P50/P90/P99、throughput、TFLOPS、expert ranges 和误差保存在
`results/moe_expert_compute_v0_a800.json`。`bandwidth_gb_per_s` 保持
`null`，没有用理论 tensor 字节数冒充硬件 DRAM 流量。

## A800 P50

| Tokens | Routing | Per-expert full (ms) | Gate+up (ms) | SwiGLU (ms) | Down (ms) | Grouped full (ms) | Speedup |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | uniform | 113.9994 | 2.0306 | 0.0184 | 1.1182 | 3.1437 | 36.26x |
| 128 | skewed | 104.6758 | 1.9057 | 0.0184 | 1.0209 | 2.9235 | 35.80x |
| 512 | uniform | 119.5187 | 2.0378 | 0.0246 | 1.1264 | 3.1734 | 37.66x |
| 512 | skewed | 115.3992 | 2.5544 | 0.0246 | 1.4029 | 3.9660 | 29.10x |
| 2048 | uniform | 120.6431 | 4.6285 | 0.0881 | 2.5088 | 7.2028 | 16.75x |
| 2048 | skewed | 126.1665 | 4.6131 | 0.0881 | 2.5088 | 7.1834 | 17.56x |
| 4096 | uniform | 124.4851 | 8.3118 | 0.1628 | 4.4242 | 12.8707 | 9.67x |
| 4096 | skewed | 138.3818 | 8.5668 | 0.1618 | 4.5445 | 13.2465 | 10.45x |

`Speedup` 使用同 case 的 Per-expert full P50 / Grouped full P50。
完整路径平均延迟计算的 TFLOPS 从 T=128 的约 3.1 增长到 T=4096 的
23.3--24.0。

## 结论与下一步

### 已测事实

- Grouped full 相对逐 active-expert launch baseline，在 8 个 case 上提升
  `9.67--37.66x`。
- 各阶段 P50 之和仅比 full P50 高 `0.2%--0.7%`，分阶段计时能够解释完整
  路径耗时。
- gate/up 占 full P50 的约 `64.2%--65.2%`，down 占约
  `34.3%--35.6%`。
- SwiGLU 只占约 `0.6%--1.3%`，单独继续优化 activation 的上限很低。
- T=4096 grouped full 达到约 `23.3--24.0 TFLOPS`。

### 推断

逐 expert baseline 随 active expert 数产生大量 kernel launches，明显具有
launch/dispatch 开销；grouped 调度消除了主要的逐 expert launch 成本。
Grouped full 的时间几乎完全由三个 W4A16 projection 解释，所以下一步应优先
考虑 gate/up 联合执行：复用同一份 hidden activation 与路由 metadata，并评估
融合 SwiGLU 是否能避免 FP32 gate/up 中间张量的写回和重读。只融合现有
SwiGLU kernel 本身不会带来显著收益。

平台上的 NCU 2024.1.1 因 `ERR_NVGPUCTRPERM`、驱动
`RmProfilingAdminOnly=1` 且容器缺少 `CAP_SYS_ADMIN` 无法读取 DRAM、L2、
occupancy 和 warp-stall counters。因此这里不能正式把 grouped full 分类为
memory-bound 或 compute-bound；以上优化方向来自可复现的阶段耗时，是待验证
假设。
