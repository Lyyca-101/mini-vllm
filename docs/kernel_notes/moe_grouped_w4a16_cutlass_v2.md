# Qwen3-MoE grouped GPTQ W4A16 CuTe V2

## 目标

V2 在 V1 的 grouped scheduler、packed INT4 dequant 和 SM80 Tensor Core MMA
基础上，尝试隐藏 activation global-to-shared latency。固定 shape 和数值契约与
V1 相同。

## 实现

每个 K tile 的 activation 仍写入原来的单个 `64x128` FP16 shared tile，但从
同步 128-bit load/store 改为 CuTe
`SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint4>`：

1. 发出 activation `cp.async` 并 commit group。
2. 同时读取当前 K tile 的 zero/scale，并执行 packed INT4 unpack/dequant。
3. MMA 前执行 `cp_async_wait<0>()` 和 CTA barrier。
4. 继续复用 V1 的 `cooperative_gemm` 和 FP32 epilogue。

该方案不增加 shared-memory footprint。尾部 `M_e % 64 != 0` 使用 cp.async
zero-fill，避免读取 expert row range 之外的 activation。

## 被否定的双 stage 方案

首先测试了两个 activation shared stages，在当前 tile MMA/dequant 时预取下一
K tile。它把 CTA shared memory 从约 32 KiB 增加到约 48 KiB。相同 T=128
uniform case 的 P50 从 V1 的 `1.033216 ms` 回退到 `1.219584 ms`（约
`+18.0%`）；因此没有保留该实现，也没有生成正式结果文件。

该结果表明在当前 tile/register 配置下，额外 shared stage 带来的 occupancy 和
同步代价高于跨 K tile overlap 收益。V2 转而采用不增加 shared memory 的同 tile
activation/dequant overlap。

## 环境与复现

- benchmark base commit：`9e12bfb6bc7f313f86adab999705089a4c7e064b`
- benchmark worktree：dirty（V2 kernel、测试、结果和本文档尚未提交）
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
  --phase grouped \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_grouped_w4a16_v2_a800.json
```

V1 对照来自已提交的 `results/moe_grouped_w4a16_v1_a800.json`。由于平台无法
访问 NCU hardware counters，`bandwidth_gb_per_s` 保持 `null`。

## A800 P50

| Tokens | Routing | V1 (ms) | V2 (ms) | V1 / V2 |
|---:|---|---:|---:|---:|
| 128 | uniform | 1.033216 | 1.021952 | 1.011x |
| 128 | skewed | 0.976896 | 0.960512 | 1.017x |
| 512 | uniform | 1.054720 | 1.024000 | 1.030x |
| 512 | skewed | 1.310720 | 1.284096 | 1.021x |
| 2048 | uniform | 2.436608 | 2.335744 | 1.043x |
| 2048 | skewed | 2.396672 | 2.314240 | 1.036x |
| 4096 | uniform | 4.313088 | 4.161536 | 1.036x |
| 4096 | skewed | 4.452352 | 4.291584 | 1.037x |

全部 case 通过 `rtol=2e-2, atol=2e-2` 的 FP32 oracle 比较；最大绝对误差为
`0.005406`。

## 结论与下一步

### 已测事实

- 单 stage cp.async 在 8/8 case 都改善 P50，收益为 `1.1%--4.3%`。
- 大 case V2 达到约 `24.0--24.7 TFLOPS`，高于 V1 的约
  `23.1--23.9 TFLOPS`。
- 增加第二个 activation shared stage 明显回退，因此当前 kernel 不适合用更多
  shared memory 换取跨 K tile overlap。

### 推断

activation load 有一部分可以被当前 tile dequant 隐藏，但它不是剩余开销的唯一
来源。下一步优先消除 zero/scale shared broadcast barrier：当前 dequant loop 的
thread stride 为 128，而 `BLOCK_N=64`，所以每个线程始终处理
`local_n = tid % 64`。可让每个线程把对应 zero/scale 各读取一次并保存在寄存器，
以少量重复 global loads 换掉 shared arrays、shared reads 和一次 CTA barrier。

## Follow-up：dequant broadcast 消融（2026-08-21）

在提交 `86ab3b4` 上重跑同机 V2 baseline，并验证了三种替代实现。所有实验均
通过 grouped gate/up、down、完整 expert compute 和 indexed 路径的 7 个 CUDA
correctness tests，但性能都没有超过 V2，因此相关 kernel 改动均未保留。

| 实验 | T=128 uniform P50 | T=4096 uniform P50 | 8-case 结论 |
|---|---:|---:|---|
| V2 shared broadcast | 1.020928 ms | 4.161536 ms | baseline |
| 每线程重复读取 zero/scale | 1.081344 ms | 4.290560 ms | 回退 3.1%--12.4% |
| `half2` unpack/dequant | 1.021440 ms | 4.169216 ms | 回退 0.05%--1.3% |
| 64-thread per-column dequant | 1.218560 ms | 4.539392 ms | 回退 9.1%--24.1% |

第一种方案移除了 barrier，但把 scale global load 从每列一次增加到每列两次；
第二种方案说明编译器生成的标量 unpack/convert 已接近 `half2` 显式写法；第三种
方案保留每列一次 scale load，但只让两个 warp 执行 dequant，指令级并行度不足。

因此 V2 的 128-thread dequant + shared zero/scale broadcast 是当前 tile 形状下
更好的实现。下一轮不再围绕该 barrier 做局部替换，应转向 block M/N tile 几何、
weight dequant 跨 row tile 复用，或更高层的 expert pipeline 融合。
