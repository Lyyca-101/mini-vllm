# Paged decode attention CuTe V1a

## 目标与改动

V1a 针对 V0 在长 context 下每个 token 执行 9 次 CTA barrier 的问题，保持
公开输入输出和 stable online-softmax 数学不变，只重做线程映射：

- 一个 32-thread CTA（单 warp）处理一个 (sequence, query_head)。
- 每个 lane 持有 4 个 head-dim 元素，覆盖 D=128。
- QK score 先在 lane 内累加 4 项，再用 5 次 warp shuffle 规约。
- lane 0 更新 FP32 running max/sum，再以 warp shuffle 广播 alpha/beta。
- 每个 lane 维护 4 个 FP32 value accumulators。
- block table entry 只由 lane 0 读取，再广播给整个 warp。
- 以递增 block offset 替代循环内的 token/block 除法和取模。
- kernel 不使用 shared memory，逐 token 循环内没有 __syncthreads()。

V1a 仍会让 GQA ratio 8 的八个 query heads 分别读取相同 K/V，也仍由每个 CTA
串行遍历完整 context。它是 barrier-removal 里程碑，不是最终优化版本。

## 环境与测量方法

- GPU：NVIDIA A800 80GB PCIe，compute capability 8.0
- NVIDIA driver：590.48.01
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- FlashAttention：2.8.3.post1
- CUTLASS/CuTe：v4.6.2
- build flags：TORCH_CUDA_ARCH_LIST=8.0、CUTLASS_PAGED_ATTN_OPT=3
- shape：FP16，Hq=32、Hkv=4、D=128，block size 256
- batch：1、4、8、16、32
- context：128、512、2048、4096、8192
- warmup：20 iterations
- samples：100 CUDA Event measurements
- benchmark commit base：038fff7f137dd335a332990d694bcf1c5ca33750
- benchmark worktree：dirty（V1a kernel、note 与结果 JSON 尚未提交）
- V0 与 V1a 使用同一 workload grid、seed、硬件和测量方法；二者在不同进程运行
- 原始结果：
  - V0：docs/kernel_notes/results/paged_decode_cutlass_v0_a800.json
  - V1a：docs/kernel_notes/results/paged_decode_cutlass_v1a_a800.json

复现：

~~~bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
CUTLASS_PAGED_ATTN_OPT=3 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_paged_decode_attention.py \
  --batch 1 4 8 16 32 \
  --context-len 128 512 2048 4096 8192 \
  --block-size 256 \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/paged_decode_cutlass_v1a_a800.json
~~~

## 正确性

现有 7 项 CuTe GPU correctness tests 全部通过，覆盖 block size 16/256 边界、
context 8192、随机 block table、共享 prefix block 和非法 active block。
完整 25-case benchmark 也全部通过 FlashAttention 对照：

- 全局最大绝对误差：0.00048828125
- V1a 结果数量：50（25 case × 2 kernels）
- tolerance：rtol=2e-2、atol=2e-2

## A800 latency

下表使用 P50。Speedup 为 V0 / V1a；V1a / Flash 大于 1 表示 V1a 更慢。

| B | Context | V0 (ms) | V1a (ms) | Speedup | Flash (ms) | V1a / Flash |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.122880 | 0.100352 | 1.22x | 0.033792 | 2.97x |
| 1 | 512 | 0.453632 | 0.360448 | 1.26x | 0.032768 | 11.00x |
| 1 | 2048 | 1.777664 | 1.403904 | 1.27x | 0.032768 | 42.84x |
| 1 | 4096 | 3.543040 | 2.793472 | 1.27x | 0.040960 | 68.20x |
| 1 | 8192 | 7.077376 | 5.573632 | 1.27x | 0.045056 | 123.70x |
| 4 | 128 | 0.125952 | 0.100352 | 1.26x | 0.032768 | 3.06x |
| 4 | 8192 | 10.073088 | 8.986624 | 1.12x | 0.073728 | 121.89x |
| 8 | 128 | 0.129536 | 0.102400 | 1.27x | 0.032768 | 3.12x |
| 8 | 8192 | 10.301952 | 9.161728 | 1.12x | 0.110592 | 82.84x |
| 16 | 128 | 0.141312 | 0.102400 | 1.38x | 0.033792 | 3.03x |
| 16 | 8192 | 10.456064 | 9.340928 | 1.12x | 0.186368 | 50.12x |
| 32 | 128 | 0.195584 | 0.104448 | 1.87x | 0.027648 | 3.78x |
| 32 | 2048 | 2.983936 | 2.426880 | 1.23x | 0.115712 | 20.97x |
| 32 | 8192 | 11.992064 | 9.705984 | 1.24x | 0.336896 | 28.81x |

完整 25-case 的 V1a P50 均优于 V0：

- 最小 speedup：1.09x
- 最大 speedup：1.87x
- 相对 FlashAttention 的剩余差距：2.97x–123.70x

## 解释与下一步

实测证明逐 token CTA barrier 是真实开销，但不是主导全部差距：

1. 短 context、大 batch 的收益最大，B32/context128 达到 1.87x；减少线程数和
   shared-memory reduction 同时降低了无效工作。
2. B1 的 V1a 延迟仍近似随 context 线性增长，说明每个 warp 串行遍历完整
   context 是长序列的主要限制。
3. 大 batch/长 context 的 V1a 仅约 0.44 estimated TFLOPS，而 FlashAttention
   明显更高；源码仍对同一 KV head 做 8 次 K/V 读取，GQA reuse 是下一重点。
4. 当前结果不足以正式判断 memory-bound 或 latency-bound，需要 Nsight 的
   DRAM throughput、L2 hit rate、occupancy 和 warp stall 数据。

下一阶段：

1. split-KV：将长 context 划分为多个 token partitions，并以稳定的
   (max, sum, weighted output) 二级规约合并，优先解决 B1 长序列并行度。
2. GQA KV reuse：同一 CTA/cluster 处理多个 query heads，减少同一 KV head 的
   重复读取；需要同时控制 B1 下 CTA 数不足的问题。
3. 对 V1a、split-KV 和 FlashAttention 采集 Nsight Compute 数据，再决定是否
   引入 CuTe TiledMma。
4. 在独立 benchmark 接近可接受范围前，不接入 engine。
