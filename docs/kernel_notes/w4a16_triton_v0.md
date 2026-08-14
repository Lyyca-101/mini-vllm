# W4A16 Triton V0

## 范围

V0 是 correctness-first 的 legacy GPTQ W4A16 kernel。在同一个 Triton
kernel 中完成：

1. 沿 K 维从 `qweight` 解包 INT4 code。
2. 沿 N 维从 `qzeros` 解包 raw zero，并执行 legacy GPTQ 的 `+1`。
3. 使用真实 `g_idx[k]` 读取 group-wise scale/zero。
4. 执行 A16 x W4 GEMM，并以 FP32 累加和输出。

当前限制：FP16 activation/scale，K/N 均为 8 的倍数。V0 没有 autotune，
固定使用 `BLOCK_M=16, BLOCK_N=64, BLOCK_K=32, num_warps=4`。

## 环境与测量方法

- GPU: NVIDIA A800 80GB PCIe, compute capability 8.0
- PyTorch: 2.6.0+cu124
- CUDA runtime reported by PyTorch: 12.4
- Triton: 3.2.0
- warmup: 20 iterations
- samples: 100 CUDA Event measurements
- dtype: FP16
- group size: 128
- benchmark commit base: `a3061f3da9f2f7fc44a87415d77bfbeb5a3bf8fe`
- benchmark worktree: dirty（V0 尚未提交）

复现：

```bash
OMP_NUM_THREADS=1 \
/root/autodl-tmp/venvs/qwen-vllm/bin/python -B \
benchmarks/kernel_bench/bench_w4a16.py \
  --case q_proj expert_down \
  --m 1 4 16 \
  --dtype float16 \
  --phase end_to_end triton \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out /tmp/w4a16_triton_v0_shape_sweep.json
```

原始结构化结果保存在
`docs/kernel_notes/results/w4a16_triton_v0_a800.json`。

## 正确性

Triton 输出与 FP32 PyTorch oracle 对齐。覆盖小 shape、矩形 shape、真实
Qwen3 projection shape 和非单调 `g_idx`。

| Shape `[M,K,N]` | max abs error | mean abs error |
|---|---:|---:|
| `[1,128,128]` | 0.000496 | 0.000062 |
| `[4,256,384]` | 0.001297 | 0.000174 |
| `[16,256,128]` | 0.001154 | 0.000179 |
| `[1,768,2048]` | 0.001636 | 0.000315 |
| `[1,2048,4096]` | 0.002667 | 0.000522 |
| `[4,2048,768]` | 0.003200 | 0.000523 |

## A800 latency

下表使用 P50；speedup 是同一进程、同一采样设置下的 PyTorch
`dequantize -> cast -> matmul` P50 除以 Triton V0 P50。

| Case | M | PyTorch E2E (ms) | Triton V0 (ms) | speedup |
|---|---:|---:|---:|---:|
| q_proj `[2048,4096]` | 1 | 0.637952 | 0.233472 | 2.73x |
| q_proj `[2048,4096]` | 4 | 0.642048 | 0.233472 | 2.75x |
| q_proj `[2048,4096]` | 16 | 0.642560 | 0.234496 | 2.74x |
| expert_down `[768,2048]` | 1 | 0.279552 | 0.126976 | 2.20x |
| expert_down `[768,2048]` | 4 | 0.278528 | 0.125952 | 2.21x |
| expert_down `[768,2048]` | 16 | 0.284672 | 0.126976 | 2.24x |

q_proj M=1 的 Triton P50/P90/P99 为
`0.233472/0.237568/0.243732 ms`。这说明本轮 100 次采样内延迟较稳定。

## 当前解释与下一步

融合已经消除了完整 FP32/FP16 权重的中间物化和多次 kernel launch，因此
显著快于 PyTorch reference。但它还不是成熟 W4A16 kernel：

- `BLOCK_M=16` 使 M=1/4 仍计算一个 16-row tile；M=1、4、16 延迟几乎不变，
  与这一源码结构一致。
- 每个逻辑 K lane 都按 `k // 8` 读取 packed word，源码层面存在同一
  INT32 word 被 8 个 K lane 请求的风险。
- V0 尚未与 vLLM 的成熟 GPTQ kernel 对比。
- 尚未采集 Nsight Compute 数据，因此不能把 V0 正式分类为
  memory-bound、compute-bound 或 latency-bound。

下一轮先实现/比较 small-M 专用映射，再做 tile/warp 参数 sweep；随后用
Nsight Compute 检查 DRAM throughput、L2 hit rate、occupancy、寄存器和
warp stall，决定继续用 Triton 优化还是为关键路径转 CUDA。
