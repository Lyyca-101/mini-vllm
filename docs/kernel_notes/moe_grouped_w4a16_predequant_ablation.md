# Grouped W4A16 pre-dequantized weight ablation

## 目的

该实验用于判断 grouped W4A16 V1 的下一步是否应优先消除在线 INT4
unpack/dequant。对照路径保持以下部分与 V1 相同：

- GPU expert tile-prefix metadata 和扁平 tile-id scheduler。
- `64x64x128` CTA/K tile、128 threads/CTA。
- activation global-to-shared staging。
- CuTe SM80 `m16n8k16` Tensor Core MMA 和 FP32 epilogue。

唯一主要差异是 weight staging：

- `grouped`：从 legacy GPTQ INT4 读取，在线 unpack、zero/scale 和 FP16
  dequant。
- `predequantized`：离线生成 contiguous FP16 `[E,N,K]`，kernel 用 128-bit
  load 直接写入相同 shared-memory layout。

预反量化过程在 benchmark 计时区间之外。`[128,768,2048]` FP16 权重占
384 MiB；对应 packed INT4 `qweight` 占 96 MiB，因此该消融在去掉 dequant
计算的同时把主要 weight global-load 字节数扩大到 4 倍。

## 环境与复现

- benchmark base commit：`11cd002994d6f93548d56ba273907770d2d13421`
- benchmark worktree：dirty（消融 kernel、benchmark、结果和本文档尚未提交）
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
  --phase grouped predequantized \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out \
    docs/kernel_notes/results/moe_grouped_w4a16_predequant_ablation_a800.json
```

原始 avg/P50/P90/P99、throughput、TFLOPS 和误差保存在对应 JSON。由于平台
无法访问 NCU hardware counters，`bandwidth_gb_per_s` 保持 `null`。

## A800 P50

| Tokens | Routing | Fused INT4 (ms) | Pre-dequant FP16 (ms) | Pre / fused |
|---:|---|---:|---:|---:|
| 128 | uniform | 1.033216 | 1.135616 | 1.099x |
| 128 | skewed | 0.975872 | 1.065984 | 1.092x |
| 512 | uniform | 1.054720 | 1.152000 | 1.092x |
| 512 | skewed | 1.310720 | 1.438720 | 1.098x |
| 2048 | uniform | 2.436096 | 2.716672 | 1.115x |
| 2048 | skewed | 2.398208 | 2.654208 | 1.107x |
| 4096 | uniform | 4.313088 | 4.814848 | 1.116x |
| 4096 | skewed | 4.449280 | 5.017600 | 1.128x |

两条路径在全部 case 上产生相同的 max/mean error；全局最大绝对误差为
`0.005406`。

## 结论

### 已测事实

- pre-dequantized 路径在 8/8 case 都更慢，P50 增加 `9.2%--12.8%`。
- 差距随 workload 增大没有消失：T=4096 时仍增加 `11.6%--12.8%`。
- fused INT4 模板化前后的 P50 与已提交 V1 基线一致，没有可见回退。

### 推断

该实验不能把“dequant 算术成本”和“权重带宽成本”完全独立，因为
pre-dequantized 路径必然读取 4 倍的主要 weight 字节。但它足以否定“离线展开
FP16 权重会形成更快上界”这一假设：当前 V1 从 INT4 压缩读取获得的收益大于
省掉在线 unpack/dequant 的收益。

下一步应保留 packed INT4 global load，尝试双缓冲 K pipeline：在当前 tile MMA
期间预取下一 tile activation，并评估能否把下一 tile 的 packed weight load 与
dequant 部分重叠。优先减少/隐藏同步 staging latency，不再考虑物化完整 FP16
expert weights。
