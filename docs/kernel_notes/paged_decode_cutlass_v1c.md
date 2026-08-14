# Paged decode attention CuTe V1b/V1c

## 优化范围

本轮在已提交的 V1a warp-local kernel 上增加两个长 context 优化。

V1b split-KV：

- context 容量大于 256 时，按 256 tokens 划分 partitions。
- 一个 warp 计算一个 (sequence, query_head, partition) 的 FP32 online-softmax
  state：partial max、partial sum 和未归一化 weighted output。
- 第二个 warp kernel 先求 global max，再以
  exp(partial_max - global_max) 稳定合并各 partition。
- context 容量不超过 256 时继续使用 V1a 单 kernel，避免 workspace 和第二次
  launch。
- 不同 sequence 可以拥有不同 context length；merge 只读取 active partitions。

V1c GQA KV reuse：

- 当 Hq/Hkv=8 且 B * Hkv * partitions >= 32 时，一个 8-warp CTA 处理同一
  KV head 的 8 个 query heads。
- 每个 token 的 K/V 只从 global memory 读取一次，存入 shared memory 后由
  8 个 warps 复用。
- ratio 不为 8 或 grouped CTA 数不足时，回退到 V1b one-warp partition，
  保持通用 GQA 契约并避免小 workload 并行度下降。
- partial merge 与 V1b 相同。

当前实现仍固定 D=128、partition size=256，尚未使用 tensor-core MMA 或
cp.async。

## 环境与测量方法

- GPU：NVIDIA A800 80GB PCIe，compute capability 8.0
- NVIDIA driver：590.48.01
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- FlashAttention：2.8.3.post1
- CUTLASS/CuTe：v4.6.2
- build flags：TORCH_CUDA_ARCH_LIST=8.0、CUTLASS_PAGED_ATTN_OPT=3
- shape：FP16，Hq=32、Hkv=4、D=128，block size=256
- batch：1、4、8、16、32
- context：128、512、2048、4096、8192
- warmup：20 iterations
- samples：100 CUDA Event measurements
- benchmark commit base：1f2680327cc4ddc91975d072eb34bedcf4dce7e8
- benchmark worktree：dirty（V1b/V1c kernel、note 与结果尚未提交）
- V1a、V1b、V1c 使用相同 workload grid、seed、硬件和测量方法，分别运行
- V1c 最终结果在 GPU 空闲时独占重复运行，以排除首轮 FlashAttention
  B1/context2048 的异常 P50
- raw results：
  - V1a：docs/kernel_notes/results/paged_decode_cutlass_v1a_a800.json
  - V1b：docs/kernel_notes/results/paged_decode_cutlass_v1b_a800.json
  - V1c：docs/kernel_notes/results/paged_decode_cutlass_v1c_a800.json

CUDA Event 覆盖扩展调用中排入当前 stream 的 partition 与 merge kernels。
wrapper 当前每次调用都会创建 output 和 FP32 partial tensors；这与当前实际
调用路径一致，但尚未实现 engine 级 workspace 复用，不能将结果解释为纯
kernel-only 延迟。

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
  --json-out docs/kernel_notes/results/paged_decode_cutlass_v1c_a800.json
~~~

## 正确性与安全性

- CuTe GPU correctness tests：8/8
- 新增 ratio=4、Hq=12、Hkv=3 case，确认非 Qwen GQA 使用通用 fallback
- 完整 V1c benchmark：25/25 case 通过 FlashAttention 对照
- 全局最大绝对误差：0.00048828125
- tolerance：rtol=2e-2、atol=2e-2
- 无效 active block 在 public Python API 中仍被同步检查并明确拒绝
- partition kernel 以负 partial sum 向 merge 传播 direct C++ invalid-block
  状态，merge 会安全输出零
- JIT 扩展名包含 Torch 版本，避免 Torch 2.5/2.6 共用缓存导致 ABI 冲突

## A800 latency

下表报告 P50。Total speedup 为 V1a / V1c，GQA speedup 为 V1b / V1c。

| B | Context | V1a (ms) | V1b (ms) | V1c (ms) | Total speedup | GQA speedup | Flash (ms) | V1c / Flash |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.100352 | 0.100352 | 0.100352 | 1.00x | 1.00x | 0.033792 | 2.97x |
| 1 | 512 | 0.360448 | 0.190464 | 0.191488 | 1.88x | 0.99x | 0.033792 | 5.67x |
| 1 | 2048 | 1.403904 | 0.194560 | 0.188416 | 7.45x | 1.03x | 0.033792 | 5.58x |
| 1 | 4096 | 2.793472 | 0.200704 | 0.192512 | 14.51x | 1.04x | 0.039936 | 4.82x |
| 1 | 8192 | 5.573632 | 0.254464 | 0.215040 | 25.92x | 1.18x | 0.045056 | 4.77x |
| 4 | 8192 | 8.986624 | 0.654336 | 0.363520 | 24.72x | 1.80x | 0.073728 | 4.93x |
| 8 | 8192 | 9.161728 | 0.998400 | 0.667648 | 13.72x | 1.50x | 0.111616 | 5.98x |
| 16 | 8192 | 9.340928 | 1.703936 | 1.217536 | 7.67x | 1.40x | 0.185344 | 6.57x |
| 32 | 128 | 0.104448 | 0.104448 | 0.104448 | 1.00x | 1.00x | 0.027648 | 3.78x |
| 32 | 2048 | 2.426880 | 0.979968 | 0.650240 | 3.73x | 1.51x | 0.114688 | 5.67x |
| 32 | 8192 | 9.705984 | 3.318784 | 2.233344 | 4.35x | 1.49x | 0.335872 | 6.65x |

完整 25-case 结果：

- V1c 相对 V1a：1.00x–25.92x
- context>=512 时，V1c 相对 V1a 全部更快
- V1c 相对 FlashAttention：2.97x–6.65x 慢
- V1c estimated throughput 在 B32/context8192 约为 1.92 TFLOPS；
  FlashAttention 同 case 约为 12.8 TFLOPS

## 解释

1. split-KV 是长 context 的主要收益来源。B1/context8192 将串行 8192-token
   loop 改为 32 个并行 partitions，P50 从 5.57 ms 降至约 0.22 ms。
2. GQA KV reuse 在 partition CTA 数足够时有效，B32/context8192 再提升约
   1.49x；B1/context512 因 grouped CTA 数不足走 fallback，性能基本不变。
3. B1/context2048 的 GQA reuse 只有约 1.03x，说明 32 个 grouped CTAs 下
   shared-memory barrier 和较低 block-level parallelism 抵消了多数流量收益。
4. V1c 仍比 FlashAttention 慢 3–7 倍，单纯继续增加 partitions 或 KV reuse
   不足以消除差距。

## 下一步

1. 用 Nsight Compute 采集 V1c 的 occupancy、DRAM throughput、L2 hit rate、
   register count、shared memory 和 warp stall reasons，确认 grouped kernel
   的 barrier 与 memory stall 占比。
2. 将 query-head × token partition 组织成小矩阵，评估 CuTe TiledMma：
   QK 使用 8×128 乘 128×token-tile，PV 使用 softmax tile 乘 V tile。
3. 引入 TiledCopy/cp.async 双缓冲 K/V token tiles，替代当前每 token 两次
   CTA barrier。
4. 把 partial workspace 变为可复用的显式 workspace，避免每次 decode
   分配 FP32 tensors，并为 CUDA graph/engine integration 做准备。
5. 完成上述 microbenchmark 后，再决定 experimental engine switch。

## bound 分类

> **待 Nsight 数据后正式填写。** 现有 source 与速度变化表明 split 前主要受
> 长 context 串行依赖限制；grouped 后可能同时受 CTA barrier、shared-memory
> pipeline 和标量 FP32 math 限制，但没有 profiler 数据前不正式分类。
