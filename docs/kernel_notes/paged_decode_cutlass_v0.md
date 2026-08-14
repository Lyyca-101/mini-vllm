# Paged decode attention CuTe V0

## 范围

V0 是 correctness-first 的 FP16 paged GQA decode attention kernel，用
CUTLASS/CuTe 描述张量与 layout，并以 CUDA 实现 stable online softmax。目标
workload 是当前 Qwen3 decode shape：

~~~text
query        [B, 32, 128]
KV cache     [num_blocks, 256, 4, 128]
block table  [B, ceil(context_len / 256)]
output       [B, 32, 128]
~~~

当前一个 CTA 处理一个 (sequence, query_head)，128 个线程分别负责一个
head-dim 元素。每个 query head 独立遍历完整 context，使用 FP32 softmax 与
value accumulation，最后写 FP16。V0 尚未使用 tensor-core MMA，定位是验证输入
契约、paged cache 索引和数值算法，不是替换 FlashAttention 的性能版本。

## 环境与测量方法

- GPU：NVIDIA A800 80GB PCIe，compute capability 8.0
- NVIDIA driver：590.48.01
- PyTorch：2.5.1+cu124
- CUDA runtime reported by PyTorch：12.4
- FlashAttention：2.8.3.post1
- CUTLASS/CuTe：v4.6.2，头文件在 /root/CUTLASS/include
- build flags：TORCH_CUDA_ARCH_LIST=8.0、CUTLASS_PAGED_ATTN_OPT=3
- dtype：FP16
- heads：Hq=32、Hkv=4、D=128，GQA ratio 8
- block size：256
- batch：1、4、8、16、32
- context length：128、512、2048、4096、8192
- 每个 case 使用确定性 seed 和随机非连续 physical block table
- warmup：每个 kernel 20 iterations
- samples：每个 kernel 100 次独立 CUDA Event 测量
- benchmark commit base：b8e471cc9b76b81384329693f0dd467ab6ab082a
- benchmark worktree：dirty（benchmark、note 与结果 JSON 尚未提交）
- 计时边界：FlashAttention 与 CuTe 都只计 attention call；CuTe 使用私有的
  已验证 launch helper，公开接口的输入检查、dtype 转换和同步不进入 Event
- bandwidth_gb_per_s 保持 null，未假设 paged cache 的实际 DRAM 流量
- tflops 使用 4 * B * Hq * context_len * D 估算 QK 与 PV 运算量

原始 50 条结构化结果保存在
docs/kernel_notes/results/paged_decode_cutlass_v0_a800.json。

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
  --json-out docs/kernel_notes/results/paged_decode_cutlass_v0_a800.json
~~~

## 正确性

完整 benchmark 的每个 case 都先执行 FlashAttention 与 CuTe，再以
rtol=2e-2, atol=2e-2 比较 FP32-cast 输出；25 个 case 全部通过：

- 全局最大绝对误差：0.00048828125
- 所有 case 中最大的 mean absolute error：0.000020250
- 长 context 的代表值 B1/context8192：max 0.000030518，mean
  0.000002488

独立 CuTe GPU 测试还会与 PyTorch FP32 reference 对齐，覆盖 block size
16/256 边界、context 8192、随机 block table、共享 prefix block 和非法 active
block id；本轮 7 项测试全部通过。

## A800 latency

下表报告 P50。CuTe / Flash 大于 1 表示 CuTe V0 更慢。平均值、P90 和 P99
保留在原始 JSON 中。

| B | Context | FlashAttention P50 (ms) | CuTe V0 P50 (ms) | CuTe / Flash |
|---:|---:|---:|---:|---:|
| 1 | 128 | 0.032768 | 0.122880 | 3.75x |
| 1 | 512 | 0.044032 | 0.453632 | 10.30x |
| 1 | 2048 | 0.033792 | 1.777664 | 52.61x |
| 1 | 4096 | 0.047104 | 3.543040 | 75.22x |
| 1 | 8192 | 0.045056 | 7.077376 | 157.08x |
| 4 | 8192 | 0.097280 | 10.073088 | 103.55x |
| 8 | 8192 | 0.129024 | 10.301952 | 79.85x |
| 16 | 8192 | 0.186368 | 10.456064 | 56.10x |
| 32 | 128 | 0.027648 | 0.195584 | 7.07x |
| 32 | 8192 | 0.336896 | 11.992064 | 35.60x |

FlashAttention 的 B1/context2048 P50 小于 B1/context512，是已测数据，不据此
推断算法随 context 加速；可能与内部 split/dispatch heuristic 有关，需要
profiling 才能解释。

## 当前解释与 V1 优先级

测量结果足以否定“直接集成 V0 替换 FlashAttention”：所有代表性 case 都更慢，
且 B1 的差距随 context 增长迅速放大。结合源码结构，目前的优化假设是：

1. V0 为 8 个共享同一 KV head 的 query heads 启动 8 个 CTA，K/V 被重复读取；
   V1 应按 (sequence, kv_head) 组织工作并复用 GQA 的 K/V。
2. V0 每个 token 的 dot-product 和 online-softmax 更新包含多次
   __syncthreads()；长 context 下同步次数线性增长。V1 应用 warp shuffle
   做规约，并按 token tile 摊薄 CTA 级同步。
3. B1/context8192 的 CuTe 延迟约为 B1/context4096 的 2 倍，符合当前串行遍历
   context 的源码结构；需要增加 sequence/KV 分块并行，再通过二级规约合并
   softmax state。
4. tensor-core MMA 只适合成块的 QK/PV 工作；应在 GQA/KV reuse 和 token
   tiling 确立后评估 CuTe TiledMma，不能预设它单独能解决同步与并行度问题。

下一步实现顺序：

1. V1a：一个 CTA 同时处理同一 KV head 的 8 个 query heads，warp shuffle
   取代逐 token CTA reduction，先验证输出和寄存器压力。
2. V1b：对长 context 做 split-KV/token partition，并用稳定 softmax state
   merge；单独测量分区与 merge 开销。
3. 对 V0/V1/FlashAttention 采集 Nsight Compute：achieved occupancy、DRAM
   throughput、L2 hit rate、register count、shared memory、warp stall reasons。
4. 只有在独立 benchmark 有明确改善后，才通过显式 experimental switch 接入
   engine decode 路径。

## bound 分类

> **待 Nsight 数据后正式填写。** 当前结果与源码强烈指向同步和重复 KV 访问，
> 但在取得 occupancy、memory throughput 与 warp stall 数据前，不把 V0 正式
> 分类为 memory-bound、compute-bound、launch-bound 或 dispatch-bound。
