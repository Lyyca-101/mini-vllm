# Qwen3-MoE Indexed Dispatch → grouped W4A16 V0

## 目标

验证 stable MoE dispatch 是否必须物化 `[T * top_k, H]` hidden buffer。V0
保留 expert-major route metadata，让 grouped W4A16 gate/up projection 通过
`token_indices` 直接读取原始 `[T,H]` hidden states。

固定 Qwen3-30B-A3B shape：`H=2048`、`N=768`、`E=128`、`top_k=8`，
FP16 activation/scales 和 legacy GPTQ INT4 expert weights。

## 实现

- dispatch 仍执行 block histogram、prefix scan 和 stable route-position kernel。
- metadata-only 接口返回 sorted expert/token/route、route positions、router
  weights 和 expert offsets，不启动 hidden scatter kernel。
- indexed grouped W4A16 保持 V2 scheduler、single-stage `cp.async`、在线
  dequant 和 SM80 Tensor Core MMA，仅在 activation load 时将 sorted assignment
  row 映射回原 token row。
- materialized V1 接口完整保留；indexed 路径是显式实验 API，不改变默认路径。

精度测试覆盖 `T=1,33,129`、uniform/skewed routing。所有 metadata 与
materialized dispatch 逐元素相同，indexed 与 materialized grouped W4A16 输出
bitwise exact，最大和平均绝对误差均为 0。

## 环境与复现

- benchmark base commit：`ffb135c8acce9fc11af316e9b9651d4816277dfd`
- benchmark worktree：dirty（V0 kernel、测试、结果和本文档尚未提交）
- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- CUTLASS/CuTe target：SM80，`-O3`
- warmup：20
- samples：100 CUDA Event measurements

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_indexed_dispatch.py \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_indexed_dispatch_v0_a800.json
```

平台不能访问 NCU hardware counters，因此 `bandwidth_gb_per_s` 保持
`null`。`logical_dispatch_hidden_copy_bytes` 是算法字节数，不是实测 DRAM
traffic。

## A800 P50

倍率均为 materialized / indexed；大于 1 表示 indexed 更快。

| Tokens | Routing | Dispatch mat/idx (ms) | Dispatch | Gate mat/idx (ms) | Gate | Full mat/idx (ms) | Full |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | uniform | 0.052224 / 0.048128 | 1.085x | 1.019904 / 1.039360 | 0.981x | 1.060864 / 1.078272 | 0.984x |
| 128 | skewed | 0.051200 / 0.047104 | 1.087x | 0.962560 / 0.980992 | 0.981x | 1.004544 / 1.018880 | 0.986x |
| 512 | uniform | 0.052224 / 0.047104 | 1.109x | 1.022976 / 1.043968 | 0.980x | 1.065472 / 1.082368 | 0.984x |
| 512 | skewed | 0.051200 / 0.047104 | 1.087x | 1.283584 / 1.308672 | 0.981x | 1.326080 / 1.345536 | 0.986x |
| 2048 | uniform | 0.091136 / 0.048128 | 1.894x | 2.380288 / 2.423808 | 0.982x | 2.461696 / 2.461696 | 1.000x |
| 2048 | skewed | 0.091136 / 0.048128 | 1.894x | 2.317312 / 2.359296 | 0.982x | 2.396160 / 2.397184 | 1.000x |
| 4096 | uniform | 0.142336 / 0.048128 | 2.957x | 4.185088 / 4.264960 | 0.981x | 4.317184 / 4.302336 | 1.003x |
| 4096 | skewed | 0.142336 / 0.048128 | 2.957x | 4.288512 / 4.354048 | 0.985x | 4.419584 / 4.392960 | 1.006x |

## 结论

### 已测事实

- 去掉 hidden scatter 后，dispatch 在所有 case 提升 `1.085x--2.957x`；当
  `T=4096` 时算法上避免 256 MiB hidden read+write。
- indexed activation load 使 gate projection 在所有 case 回退
  `1.5%--2.0%`，说明间接地址计算/访存抵消了 scatter 节省。
- 完整路径在 `T<=512` 回退 `1.4%--1.6%`，`T=2048` 基本持平，
  `T=4096` 仅提升 `0.35%--0.61%`。
- 尝试在每个 CTA 的 shared memory 中缓存 64 个 token index，会引入额外同步
  和 shared-memory footprint；`T=4096, skewed` 的 indexed full P50 从约
  `4.393 ms` 回退到 `4.892 ms`，因此该尝试未保留。

### 决策

保留 indexed API、测试和 benchmark 作为可复现实验，但不设置默认 selector，
也不依据当前噪声量级宣称通用加速。若上层确实存在 `T>=4096` 的稳定 workload，
应在完整 expert MLP 和多层端到端链路中复测后再考虑阈值启用。

下一轮优化不继续增加 indexed load 的 shared staging；更值得验证的是减少
grouped W4A16 主 kernel 本身的 dequant/barrier 开销，或在完整 expert pipeline
层面融合 metadata 消费，避免用一个约 2% 的 GEMM 回退换 dispatch 的局部收益。
