# Qwen3-MoE grouped GPTQ W4A16 CuTe V3

## 目标

V3 调整 grouped W4A16 的 CTA tile geometry，目标是在不改变 GPTQ 数值契约、
expert scheduler 或公开接口的前提下，减少同一个 row tile 对 activation 的重复
加载。gate/up 固定 `K=2048,N=768`，down 固定 `K=768,N=2048`。

## 实现

V2 使用 `BlockM=64,BlockN=64,BlockK=128`。V3 保持 M/K tile 不变，将
`BlockN` 扩大到 128：

- gate/up 的 N tiles 从 12 降到 6；down 从 32 降到 16。
- hidden shared layout 保持 `64x128` FP16（16 KiB）。
- weight shared layout 扩为 `128x128` FP16（32 KiB）。
- 每个 CTA 的 static shared memory 合计 48 KiB。
- `BlockN=kThreads=128`，每个线程固定负责一个 N 列；zero/scale 直接保存在
  寄存器中，不再使用 shared broadcast arrays 和对应 CTA barrier。
- activation 继续通过单 stage `cp.async` 与当前 K tile 的在线 INT4 dequant
  重叠；MMA 和 FP32 epilogue 契约不变。

`cuobjdump --dump-resource-usage` 的静态 cubin 数据：

| 实例 | Registers/thread | Static shared | Local |
|---|---:|---:|---:|
| gate/up materialized | 126 | 49152 B | 0 B |
| gate/up indexed | 128 | 49152 B | 0 B |
| down | 127 | 49152 B | 0 B |

这些是编译资源数据，不是 NCU 运行时 profiling counters。

## 环境与复现

- benchmark base commit：`161be47c080c9ce456aa43242ab4214336f4e969`
- benchmark worktree：dirty（V3 kernel、结果和本文档尚未提交）
- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- CUTLASS/CuTe target：SM80，`-O3`
- warmup：20
- samples：100 CUDA Event measurements

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_grouped_w4a16.py \
  --phase grouped --warmup-iters 20 --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_grouped_w4a16_v3_a800.json

env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_grouped_w4a16.py \
  --projection down --phase grouped \
  --warmup-iters 20 --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_grouped_w4a16_down_v1_a800.json

env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_expert_compute.py \
  --phase per_expert_full gate_up swiglu down full \
  --warmup-iters 20 --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_expert_compute_v1_a800.json
```

平台不能访问 NCU hardware counters，因此 `bandwidth_gb_per_s` 保持
`null`，不将理论流量当成实测 DRAM throughput。

## Gate/up A800 P50

| Tokens | Routing | V2 BlockN64 (ms) | V3 BlockN128 (ms) | V2 / V3 |
|---:|---|---:|---:|---:|
| 128 | uniform | 1.021952 | 0.959488 | 1.065x |
| 128 | skewed | 0.960512 | 0.816128 | 1.177x |
| 512 | uniform | 1.024000 | 0.966144 | 1.060x |
| 512 | skewed | 1.284096 | 1.125376 | 1.141x |
| 2048 | uniform | 2.335744 | 1.911808 | 1.222x |
| 2048 | skewed | 2.314240 | 1.895424 | 1.221x |
| 4096 | uniform | 4.161536 | 3.402752 | 1.223x |
| 4096 | skewed | 4.291584 | 3.444224 | 1.246x |

## Down A800 P50

| Tokens | Routing | V0 BlockN64 (ms) | V1 BlockN128 (ms) | V0 / V1 |
|---:|---|---:|---:|---:|
| 128 | uniform | 1.116160 | 0.826368 | 1.351x |
| 128 | skewed | 1.013248 | 0.745472 | 1.359x |
| 512 | uniform | 1.124352 | 0.838144 | 1.342x |
| 512 | skewed | 1.401856 | 1.067008 | 1.314x |
| 2048 | uniform | 2.505216 | 1.961984 | 1.277x |
| 2048 | skewed | 2.507776 | 1.922048 | 1.305x |
| 4096 | uniform | 4.414464 | 3.450880 | 1.279x |
| 4096 | skewed | 4.544512 | 3.550208 | 1.280x |

## 完整 Expert MLP A800 P50

完整路径包含 grouped gate、grouped up、SwiGLU 和 grouped down。

| Tokens | Routing | V0 (ms) | V1 (ms) | V0 / V1 |
|---:|---|---:|---:|---:|
| 128 | uniform | 3.143680 | 2.728960 | 1.152x |
| 128 | skewed | 2.923520 | 2.358272 | 1.240x |
| 512 | uniform | 3.173376 | 2.768896 | 1.146x |
| 512 | skewed | 3.965952 | 3.302912 | 1.201x |
| 2048 | uniform | 7.202816 | 5.825536 | 1.236x |
| 2048 | skewed | 7.183360 | 5.771776 | 1.245x |
| 4096 | uniform | 12.870656 | 10.413056 | 1.236x |
| 4096 | skewed | 13.246464 | 10.518016 | 1.259x |

## 正确性

- `tests.kernels.test_cutlass_grouped_w4a16`：7/7 通过。
- 覆盖 gate/up、down、完整 expert MLP、indexed activation、稀疏 experts 和
  `M_e=65` 尾部 row tile。
- gate/up 最大绝对误差：`0.005406`。
- down 最大绝对误差：`0.004316`。
- 完整 expert MLP 最大绝对误差：`0.143890`，最大 mean absolute error：
  `0.005772`，满足现有完整链路 tolerance。

## 被拒绝的 BlockM=128 实验

收尾实验保持 `BlockN=128,BlockK=128`，把 `BlockM` 从 64 扩为 128，目标是让
一次在线反量化的 weight tile 服务两倍 rows。由于 hidden 和 weight layout 均为
`128x128` FP16，kernel 使用 64 KiB opt-in dynamic shared memory。静态 cubin
显示 gate/up 为 234 registers/thread、down 为 230 registers/thread，均无
local-memory spill；相比 V3 的 126--128 registers/thread 和 48 KiB shared
memory，资源压力明显增大。

完整 Expert MLP 的 A800 P50 如下。`V3 / BlockM128` 大于 1 表示实验版本更快：

| Tokens | Routing | V3 (ms) | BlockM128 (ms) | V3 / BlockM128 |
|---:|---|---:|---:|---:|
| 128 | uniform | 2.728960 | 3.519488 | 0.775x |
| 128 | skewed | 2.358272 | 3.207168 | 0.735x |
| 512 | uniform | 2.768896 | 3.565568 | 0.777x |
| 512 | skewed | 3.302912 | 3.692032 | 0.895x |
| 2048 | uniform | 5.825536 | 5.095936 | 1.143x |
| 2048 | skewed | 5.771776 | 5.863424 | 0.984x |
| 4096 | uniform | 10.413056 | 8.271360 | 1.259x |
| 4096 | skewed | 10.518016 | 8.157696 | 1.289x |

原始结果保存在
`docs/kernel_notes/results/moe_expert_compute_blockm128_rejected_a800.json`。实验版本
通过相同的 7 个 correctness tests，但只在 3/8 完整链路 case 提升；`T=128`
和 `T=512` 全部回退，因此没有替换 V3。根据 tile geometry 推断，小 expert rows
产生的 padded MMA，以及寄存器/shared-memory 增长造成的 occupancy 下降，抵消了
weight-dequant 复用收益。由于 NCU counters 不可用，这一原因仍属于推断。

## 结论

### 已测事实

- gate/up 在 8/8 case 提升 `1.060x--1.246x`。
- down 在 8/8 case 提升 `1.277x--1.359x`。
- 完整 expert MLP 在 8/8 case 提升 `1.146x--1.259x`。
- V3 没有引入 local-memory spill；static shared memory 为 48 KiB。

### 推断

收益随较大 token/expert rows 增强，并且 down 的收益高于 gate/up，符合
BlockN 翻倍后减少 activation 重复加载和 CTA 数量的预期。但由于无法取得 DRAM、
L2 和 warp-stall counters，不能仅凭延迟正式判定为 memory-bound 或 launch-bound。

`BlockM=128` 收尾实验未达到稳定提升门槛，代码已回退。grouped W4A16 的 tile
调优在 V3 结束，下一步进入 Decoder Block 的下一个未完成算子。
