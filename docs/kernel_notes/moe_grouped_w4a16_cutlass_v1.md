# Qwen3-MoE grouped GPTQ W4A16 CuTe V1

## 范围与契约

V1 优化 Qwen3-30B-A3B checkpoint 中单次 expert `gate_proj` 或
`up_proj`，保持 V0 的 grouped scheduler 和输出契约：

```text
activation:      [sum(M_e), 2048]       FP16
qweight:         [128, 256, 768]        packed INT4
qzeros:          [128, 16, 96]          packed legacy GPTQ zero
scales:          [128, 16, 768]         FP16
g_idx:           [128, 2048]            canonical INT32/INT64
expert_offsets:  [129]                  INT32/INT64
output:          [sum(M_e), 768]        FP32
group_size = 128, top_k = 8
```

本地 `/opt/models/Qwen3-30B-A3B-GPTQ-Int4/quantize_config.json` 记录
`bits=4`、`group_size=128`、`sym=true`、`desc_act=false`。因此 V1 只支持
`g_idx[k] = k // 128`；Python 公开入口显式拒绝非 canonical `g_idx`。内核利用
该契约直接由 K tile 计算 group，不再逐 weight 读取 `g_idx`。

该 kernel 仍只表示一次 gate 或 up projection，不包含另一个 projection、
SwiGLU activation、down projection、dispatch 或 combine。

## V1 实现

- 保留 V0 的 GPU expert tile-prefix metadata kernel 和扁平 tile-id 调度。
- output tile 为 `64x64`，K tile 为 128，使用 128 threads/CTA。
- activation 使用 128-bit global-to-shared loads。
- 每个 INT32 `qweight` 只读取一次，并一次解出 8 个 FP16 weight。
- 每个 K tile、每个 N 只读取一次 zero 和 scale，在 shared memory 中复用。
- 使用 CuTe `SM80_16x8x16_F32F16F16F32_TN` Tensor Core MMA，FP32
  accumulate/output。
- global-to-shared staging 仍是同步的，K loop 每轮仍有 staging/MMA barrier。

## 正确性

完整 8-case benchmark 的 `per_expert` 和 `grouped` 阶段都通过
`rtol=2e-2, atol=2e-2` 的 FP32 oracle 比较。全部 case 的最大绝对误差为
`0.005409`。CUDA targeted test 还覆盖大量空 expert、`M_e=65` 的非整
`BLOCK_M=64` 尾部，以及非 canonical `g_idx` 的显式拒绝；该 case 的
max/mean error 为 `0.003577/0.000524`。

## 环境与复现

- benchmark base commit：`4cdf4afb87abb46e2425c999b880575c555691e5`
- benchmark worktree：dirty（V1 kernel、测试、结果和本文档尚未提交）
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
  benchmarks/kernel_bench/bench_moe_grouped_w4a16.py \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_grouped_w4a16_v1_a800.json
```

原始 avg/P50/P90/P99、throughput、TFLOPS、expert ranges 和误差保存在
`results/moe_grouped_w4a16_v1_a800.json`。V0 对照来自已提交的
`results/moe_grouped_w4a16_v0_a800.json`。没有可用的 NCU performance
counters，因此 `bandwidth_gb_per_s` 保持 `null`。

## A800 P50

| Tokens | Routing | V0 grouped (ms) | V1 grouped (ms) | V0 / V1 | Per-expert / V1 | V1 TFLOPS |
|---:|---|---:|---:|---:|---:|---:|
| 128 | uniform | 2.951168 | 1.033216 | 2.86x | 46.32x | 3.066 |
| 128 | skewed | 2.576384 | 0.976896 | 2.64x | 43.48x | 3.293 |
| 512 | uniform | 2.958336 | 1.054720 | 2.80x | 49.03x | 12.156 |
| 512 | skewed | 3.716096 | 1.310720 | 2.84x | 37.06x | 9.793 |
| 2048 | uniform | 6.774784 | 2.436608 | 2.78x | 21.54x | 21.122 |
| 2048 | skewed | 6.777856 | 2.396672 | 2.83x | 22.27x | 21.508 |
| 4096 | uniform | 12.256256 | 4.313088 | 2.84x | 12.14x | 23.881 |
| 4096 | skewed | 12.681216 | 4.452352 | 2.85x | 12.86x | 23.120 |

`V1 TFLOPS` 使用 benchmark 的平均延迟计算，其余 latency/speedup 列使用 P50。

## 结论与下一步

### 已测事实

- 相对同 case 的 V0 grouped kernel，V1 P50 在全部 8 个 case 提升
  `2.64--2.86x`。
- 相对逐 active-expert launch baseline，V1 P50 提升 `12.14--49.03x`。
- T=4096 时 V1 达到约 `23.1--23.9 TFLOPS`，而 V0 只有约
  `8.1--8.4 TFLOPS`。
- T=2048/4096 时 uniform 与 skewed 的 grouped latency 接近，说明当前 GPU
  tile-prefix scheduler 对路由不均衡具有较好的稳定性。

### 推断

V1 已实际使用 Tensor Core，但大 case throughput 仍远低于同 shape FP16
grouped GEMM 曾测得的约 119--130 TFLOPS。结合每个 K tile 仍执行同步
activation staging、INT4 unpack/dequant 和两次 CTA barrier，可推断下一阶段更
可能受 dequant/staging pipeline 限制，而不是 V0 的标量内积限制。由于缺少 NCU
counters，这不是正式的 memory-bound 或 compute-bound 分类。

下一步先增加保持相同 MMA tile 的 pre-dequantized-weight 对照，量化
unpack/dequant 的代价；若对照证实 staging gap，再实现双缓冲 K pipeline，优先
重叠 activation load 与当前 tile MMA，并评估是否值得进一步 warp-specialize
weight dequant。该消融应先于继续修改 grouped scheduler。
