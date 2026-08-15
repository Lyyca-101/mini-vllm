# Paged decode attention CuTe V1b/V1c/V1d/V1e/V1f/V1g

## 优化范围

本轮在已提交的 V1a warp-local kernel 上增加五个长 context 优化和一个短
context 优化。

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

V1d token tile：

- grouped kernel 每次把同一 KV head 的 32 个 K/V tokens 搬入 shared memory。
- 32 个 token 的 paged physical block 和 block offset 只由前 32 个线程计算
  一次，避免所有 K/V loader 重复执行 64-bit 地址计算。
- 256-token partition 的 CTA barriers 从 V1c 的 512 次降到 25 次：一次初始
  barrier，加上每个 tile 的 metadata、K/V load 和 tile-reuse 三次 barrier。
- 保持 V1c 的 FP32 online-softmax 更新顺序、split merge 和通用 fallback。

V1e cp.async vector copy：

- grouped kernel 将 V1d 的标量 K/V global-to-shared copy 改为 128-bit CuTe
  SM80 cp.async，每个向量覆盖 8 个 FP16 元素。
- K 和 V shared tile 均按 16 bytes 对齐；SASS 确认生成
  `LDGSTS.E.BYPASS.LTC128B.128`、`LDGDEPBAR` 和 `DEPBAR`。
- 当前是单级流水：每个 tile 发出 cp.async 后立即 commit/wait，再进入计算。
  因此本版收益来自向量化的 global-to-shared 路径和更少的 copy 指令，尚无
  copy/compute overlap。
- 保持 V1d 的 32-token tile、paged metadata 复用、online-softmax 数值顺序和
  fallback 路径。

V1f grouped direct：

- 最大 context 容量不超过 256、Hq/Hkv=8 且 B * Hkv >= 4 时，一个 8-warp
  CTA 直接生成同一 KV head 的 8 个 query-head outputs。
- 使用与 V1e grouped partition 相同的 32-token shared K/V tile 和 128-bit
  cp.async，但直接归一化写出 FP16，不创建 partial workspace，也不启动 merge。
- CTA 数少于 4 或非 Qwen GQA ratio 继续走 V1a one-warp direct kernel。
- 长 context dispatch 和 V1e grouped partition kernel 不变。

V1g adaptive partition：

- split kernel 将 partition size 从编译期常量改为运行时参数，在 P128 和
  P256 之间 dispatch；direct 路径不变。
- 仅对 Hq/Hkv=8 的 Qwen3 GQA workload 启用自适应策略。最大 context 容量
  不超过 4096 时，P256 grouped CTA 数少于 2048 选择 P128；更长 context
  时，CTA 数少于 512 选择 P128；其余情况保留 P256。
- P128 为低并行度 workload 提供更多 partition CTAs；达到阈值后保留 P256，
  避免更多 partial workspace 和 merge 工作抵消收益。
- P512 的代表形状实验在低 batch 明显变慢，因此未保留。

当前实现仍固定 D=128，尚未使用 tensor-core MMA，
cp.async 也尚未使用双缓冲来重叠 copy 与 compute。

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
- V1d benchmark commit base：f32c61b96cb27d8830eb3da9ec6f8d3b4ff54c0d
- V1d benchmark worktree：dirty（V1d kernel、note 与结果尚未提交）
- V1e benchmark commit base：086b4d192fe4ee16a812d164279bea0274fe0eb0
- V1e benchmark worktree：dirty（V1e kernel、label、note 与结果尚未提交）
- V1f benchmark commit base：05cb5cb359227db8c7de733b2421c2d503bbe040
- V1f benchmark worktree：dirty（V1f kernel、tests、note 与结果尚未提交）
- V1g benchmark commit base：456f3e83dc2b63c83260fef5247b33b29da8aec1
- V1g benchmark worktree：dirty（V1g kernel、tests、note 与结果尚未提交）
- V1a、V1b、V1c、V1d、V1e、V1f、V1g 使用相同 workload grid、seed、硬件和测量方法，分别运行
- V1c 最终结果在 GPU 空闲时独占重复运行，以排除首轮 FlashAttention
  B1/context2048 的异常 P50
- raw results：
  - V1a：docs/kernel_notes/results/paged_decode_cutlass_v1a_a800.json
  - V1b：docs/kernel_notes/results/paged_decode_cutlass_v1b_a800.json
  - V1c：docs/kernel_notes/results/paged_decode_cutlass_v1c_a800.json
  - V1d：docs/kernel_notes/results/paged_decode_cutlass_v1d_a800.json
  - V1e：docs/kernel_notes/results/paged_decode_cutlass_v1e_a800.json
  - V1f：docs/kernel_notes/results/paged_decode_cutlass_v1f_a800.json
  - V1g：docs/kernel_notes/results/paged_decode_cutlass_v1g_a800.json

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
  --json-out docs/kernel_notes/results/paged_decode_cutlass_v1g_a800.json
~~~

## 正确性与安全性

- CuTe GPU correctness tests：9/9
- 新增 ratio=4、Hq=12、Hkv=3 case，确认非 Qwen GQA 使用通用 fallback
- 完整 V1c benchmark：25/25 case 通过 FlashAttention 对照
- 完整 V1d benchmark：25/25 case 通过 FlashAttention 对照
- 完整 V1e benchmark：25/25 case 通过 FlashAttention 对照
- 完整 V1f benchmark：25/25 case 通过 FlashAttention 对照
- 完整 V1g benchmark：25/25 case 通过 FlashAttention 对照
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

## V1d token-tile 结果

下表报告最终独占运行的 P50，Speedup 为 V1c / V1d。

| B | Context | V1c (ms) | V1d (ms) | Speedup | Flash (ms) | V1d / Flash |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2048 | 0.188416 | 0.119808 | 1.57x | 0.032768 | 3.66x |
| 1 | 4096 | 0.192512 | 0.123904 | 1.55x | 0.039936 | 3.10x |
| 1 | 8192 | 0.215040 | 0.149504 | 1.44x | 0.045056 | 3.32x |
| 4 | 512 | 0.186368 | 0.117760 | 1.58x | 0.032768 | 3.59x |
| 4 | 8192 | 0.363520 | 0.276480 | 1.31x | 0.073728 | 3.75x |
| 8 | 8192 | 0.667648 | 0.514048 | 1.30x | 0.110592 | 4.65x |
| 16 | 8192 | 1.217536 | 0.908288 | 1.34x | 0.184320 | 4.93x |
| 32 | 2048 | 0.650240 | 0.497664 | 1.31x | 0.114688 | 4.34x |
| 32 | 8192 | 2.233344 | 1.739776 | 1.28x | 0.335872 | 5.18x |

完整 25-case 结果中，19 个实际进入 grouped token-tile 路径的 case 全部提升
1.28x–1.58x。B1/context512 因 grouped CTA 数不足继续走 V1b fallback，
context128 继续走 V1a direct kernel，两类路径均基本不变。V1d 相对
FlashAttention 的差距收窄为 3.03x–5.81x。

最终 grouped kernel 静态资源为 48 registers/thread 和 16644 B shared
memory/CTA；按 SM80 资源上限估算最多 5 CTAs/SM，即 40 resident warps、
62.5% theoretical occupancy。实际 achieved occupancy 仍需 NCU counters。

## V1e cp.async 结果

下表报告 P50，Speedup 为 V1d / V1e。这里只列代表形状，完整 25-case 数据保存在
raw JSON 中。

| B | Context | V1d (ms) | V1e (ms) | Speedup | Flash (ms) | V1e / Flash |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2048 | 0.119808 | 0.097280 | 1.23x | 0.033792 | 2.88x |
| 1 | 4096 | 0.123904 | 0.101376 | 1.22x | 0.040960 | 2.48x |
| 1 | 8192 | 0.149504 | 0.124928 | 1.20x | 0.045056 | 2.77x |
| 4 | 512 | 0.117760 | 0.095232 | 1.24x | 0.033792 | 2.82x |
| 4 | 8192 | 0.276480 | 0.245760 | 1.13x | 0.073728 | 3.33x |
| 8 | 8192 | 0.514048 | 0.411648 | 1.25x | 0.110592 | 3.72x |
| 16 | 8192 | 0.908288 | 0.727040 | 1.25x | 0.185856 | 3.91x |
| 32 | 2048 | 0.497664 | 0.396288 | 1.26x | 0.115712 | 3.42x |
| 32 | 8192 | 1.739776 | 1.396736 | 1.25x | 0.337920 | 4.13x |

19 个实际进入 grouped 路径的 case 全部提升 1.125x–1.377x，P50 加速几何
平均为 1.242x。context128 direct 路径与 B1/context512 fallback 没有被修改，
其约 1% 内变化视为测量噪声。V1e 相对同轮 FlashAttention 在 grouped case
仍慢 2.475x–4.133x。

V1e grouped kernel 静态资源为 50 registers/thread 和 16644 B shared
memory/CTA；仍可按 SM80 资源上限驻留 5 CTAs/SM，即 40 resident warps、
62.5% theoretical occupancy，与 V1d 的 CTA residency 相同。寄存器从 48
小幅增至 50，没有跨过下一驻留档位。

## V1f grouped-direct 结果

下表报告 context128 的 P50，Speedup 为 V1e / V1f。

| B | V1e (ms) | V1f (ms) | Speedup | V1f / Flash |
|---:|---:|---:|---:|---:|
| 1 | 0.100352 | 0.048128 | 2.09x | 1.47x |
| 4 | 0.100352 | 0.048128 | 2.09x | 1.47x |
| 8 | 0.102400 | 0.048128 | 2.13x | 1.47x |
| 16 | 0.102400 | 0.049152 | 2.08x | 1.45x |
| 32 | 0.104448 | 0.057344 | 1.82x | 2.07x |

5 个 context128 case 全部进入 grouped-direct 路径并提升 1.821x–2.128x，
P50 加速几何平均为 2.037x。补充对 B1/B4/B8/B16/B32、context64/128/256
共 15 个形状做了强制 V1a fallback A/B，全部提升 1.657x–2.465x，几何平均
为 2.031x，因此最终 dispatch 阈值从 32 下调为 4。其余 20 个长 context
case 的 V1e/V1f 比值为 0.993x–1.008x，没有可测量回归。

grouped-direct kernel 静态资源为 46 registers/thread 和 16644 B shared
memory/CTA；按 SM80 上限估算可驻留 5 CTAs/SM，即 40 resident warps、
62.5% theoretical occupancy。V1a one-warp direct kernel 虽无 shared memory，
但受每 SM 最多 32 CTAs 限制，理论最多 32 resident warps、50% occupancy。
V1f 同时减少 8 倍重复 K/V global loads，并提高静态 resident warps。

## V1g adaptive-partition 结果

最终 25-case 运行中，策略命中的 15 个 P128 case 相对 V1f 固定 P256 的
P50 加速几何平均为 1.235x，范围为 1.018x–1.781x。5 个保留 P256 的 case
几何平均为 0.9999x，范围为 0.9986x–1.0007x；20 个长 context case 的
整体几何平均加速为 1.172x。

| B | Context | V1f P256 (ms) | V1g (ms) | Speedup | Partition |
|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 0.191488 | 0.107520 | 1.78x | 128 |
| 1 | 2048 | 0.097280 | 0.063488 | 1.53x | 128 |
| 1 | 8192 | 0.123904 | 0.107520 | 1.15x | 128 |
| 4 | 2048 | 0.113664 | 0.086016 | 1.32x | 128 |
| 8 | 4096 | 0.236544 | 0.230400 | 1.03x | 128 |
| 16 | 8192 | 0.727040 | 0.727040 | 1.00x | 256 |
| 32 | 2048 | 0.396288 | 0.380928 | 1.04x | 128 |
| 32 | 4096 | 0.714752 | 0.715776 | 1.00x | 256 |
| 32 | 8192 | 1.397760 | 1.396736 | 1.00x | 256 |

提高到 50 次预热、200 次采样复测策略边界后，B16/context8192 与
B32/context4096 均和 V1f P50 完全一致。P512 在 B1/context2048 为
0.363520 ms，远慢于 P256 的 0.097280 ms，说明继续增大 partition 会导致
低 batch 并行度不足。

运行时 partition 参数没有改变静态 kernel 档位：grouped partition 仍为
50 registers/thread、16644 B shared memory/CTA，merge 仍为
33 registers/thread。收益因此归因于 dispatch 暴露的 CTA 并行度变化，而非
kernel 资源用量变化；缺少 NCU counters 时不进一步声称具体 stall 原因。

### 双缓冲实验

V1e 之后还测试了两个未保留的候选：

- 16-token 双缓冲保持 16644 B shared memory 和 5 CTAs/SM，但 256-token
  partition 的 tile/barrier 数增加；8 个代表 grouped case 全部慢约 1%–7%。
- 32-token 双缓冲把 shared memory 增至 33284 B，驻留降到 4 CTAs/SM。
  低 CTA 数 case 最多提升约 3.3%，但 B32 代表 case 慢约 3.5%–4.5%。

因此统一的双缓冲替换没有进入 V1f。缺少 NCU counter 时，这些结论仅基于
CUDA Event P50 和静态资源，不宣称具体 warp-stall 原因。

## 解释

1. split-KV 是长 context 的主要收益来源。B1/context8192 将串行 8192-token
   loop 改为 32 个并行 partitions，P50 从 5.57 ms 降至约 0.22 ms。
2. GQA KV reuse 在 partition CTA 数足够时有效，B32/context8192 再提升约
   1.49x；B1/context512 因 grouped CTA 数不足走 fallback，性能基本不变。
3. B1/context2048 的 GQA reuse 只有约 1.03x，说明 32 个 grouped CTAs 下
   shared-memory barrier 和较低 block-level parallelism 抵消了多数流量收益。
4. V1c 仍比 FlashAttention 慢 3–7 倍，单纯继续增加 partitions 或 KV reuse
   不足以消除差距。

## NCU 尝试与 kernel 时间拆分

在 commit `f32c61b96cb27d8830eb3da9ec6f8d3b4ff54c0d` 上使用 Nsight
Compute 2024.1.1 尝试采集 `LaunchStats`、`Occupancy`、
`SpeedOfLight`、`MemoryWorkloadAnalysis` 和 `WarpStateStats`。即使只保留
`LaunchStats`，NCU 仍在任何 kernel 数据产生前退出：

~~~text
ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU
Performance Counters on the target device 0.
~~~

平台诊断结果为：

- `/proc/driver/nvidia/params`：`RmProfilingAdminOnly: 1`
- 当前容器 capability bounding set 不包含 `CAP_SYS_ADMIN`
- 因此容器内的 root 也不能访问 GPU performance counters

该限制需要由平台以 `CAP_SYS_ADMIN` 启动容器，或由宿主机管理员调整 NVIDIA
profiling 权限；本次没有修改宿主机驱动参数或重载驱动。以下命令可在权限开放
后复现 B32/context8192 的主 kernel 采集：

~~~bash
/usr/local/cuda/bin/ncu \
  --section LaunchStats \
  --section Occupancy \
  --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section WarpStateStats \
  --kernel-name 'regex:paged_decode_attention_grouped_partition_kernel' \
  --kernel-name-base function \
  --launch-skip 1 \
  --launch-count 1 \
  /root/miniconda3/bin/python -B \
    benchmarks/kernel_bench/bench_paged_decode_attention.py \
    --batch 32 \
    --context-len 8192 \
    --phase cutlass \
    --warmup-iters 0 \
    --bench-iters 1
~~~

为了在不读取硬件 counters 的情况下确定 component-level 优先级，补充使用
PyTorch profiler 的 CUDA timeline；每个 case 预热 5 次、采样 10 或 20 次。
这不是 NCU counter 结果，不能提供 DRAM、L2 或 warp-stall 分类。

| Case | CUDA kernel | GPU time / invocation | 占两个 split kernels |
|---|---|---:|---:|
| B1/context8192 | grouped partition | 185.359 us | 92.1% |
| B1/context8192 | merge | 15.901 us | 7.9% |
| B32/context8192 | grouped partition | 2184.284 us | 98.4% |
| B32/context8192 | merge | 34.573 us | 1.6% |
| B32/context128 | direct V1a | 94.604 us | N/A |

`cuobjdump --dump-resource-usage` 的静态编译结果：

| CUDA kernel | Threads/CTA | Registers/thread | Static shared memory |
|---|---:|---:|---:|
| direct V1a | 32 | 45 | 0 B |
| grouped direct V1f | 256 | 46 | 16644 B |
| one-warp partition fallback | 32 | 48 | 0 B |
| grouped partition V1c | 256 | 36 | 512 B |
| grouped partition V1d | 256 | 48 | 16644 B |
| grouped partition V1e/V1g | 256 | 50 | 16644 B |
| merge | 32 | 33 | 0 B |

按 SM80 每 SM 65536 registers 和 2048 threads 静态估算，V1c grouped kernel
最多 7 CTAs/SM、56 resident warps、87.5% theoretical occupancy；V1d 因
register 增加而最多 5 CTAs/SM、40 resident warps、62.5% theoretical
occupancy。V1d 的实际延迟仍全面下降，说明减少 barrier 和重复地址计算的收益
超过静态 occupancy 损失；实际 achieved occupancy 仍需 NCU 验证。V1e 虽增加到
50 registers/thread，但仍保持 5 CTAs/SM 的静态驻留上限。

这些数据确认：

1. B32 长 context 应优先优化 grouped partition 主循环；merge 优化即使完全
   消除，理论收益也只有约 1.6%。
2. V1d 将 256-token partition 的 CTA barrier 从 512 次降至 25 次，在所有
   进入 grouped 路径的 case 上获得 1.28x–1.58x 加速。
   V1e 的 128-bit cp.async copy 在同一 grouped case 集合上进一步获得
   1.125x–1.377x 加速。
3. V1f 的 grouped direct 使 B1–B32/context128 提升 1.82x–2.13x，
   并在 context64/256 的补充 A/B 中保持收益；短 context 的主要差距已从
   重复 K/V loads 转向 grouped kernel 内部计算。
4. V1g 的自适应 P128 在低 CTA 数长 context 上提升 1.018x–1.781x；当
   P256 CTA 数达到阈值后收益消失，因此不再继续缩小 partition。
5. workspace 复用对 CUDA graph integration 仍然必要，但不是当前
   B32/context8192 kernel 延迟的第一优化项。

## mini-vLLM 实验接入

V1g 已通过显式 `decode_attention_backend` 配置接入 mini-vLLM。默认值仍为
`flash`；`cutlass` 只在 eager 模式运行，prefill 保持 FlashAttention，mixed
batch 只替换 decode slice。ModelRunner 在模型初始化时检查 FP16、D=128、
block_size=256 和合法 GQA；不满足契约时发出 warning，并把 effective backend
记录为 `flash`。

`bench.py` 的 JSON 新增 requested/effective backend，并在 phase stats 中增加
decode-only step avg/P50/P90，便于相同 eager workload 对比 TPOT 与 decode
step。backend 解析、纯 decode、mixed decode slice、phase metrics 和 CLI 测试为
11/11；加入 ratio=2 及真实 Attention.decode 路由后 CUDA correctness 为
11/11，新增 case 最大绝对误差 0.000096。

目标权重位于 `/opt/models/Qwen3-30B-A3B-GPTQ-Int4`，但其配置为
`Qwen3MoeForCausalLM`、`model_type=qwen3_moe` 和 GPTQ INT4。当前 mini-vLLM
registry 只支持 dense `qwen3`/`llama`，loader 也不能把 GPTQ
`qweight/qzeros/scales/g_idx` 装入现有 dense FP16 参数，因此不能用该目录运行
本轮 `bench.py` A/B。`scripts/qwen3_gptq_smoke.py` 使用 upstream vLLM，
不能验证 mini-vLLM 的 CUTLASS attention 接入。

端到端数据需要一个兼容的 FP16 dense D=128 模型，或者先完成 Qwen3-MoE
模型层、GPTQ loader 和 MoE kernels；本轮不伪造 TPOT/吞吐结果。

## 下一步

1. 将 query-head × token tile 组织成小矩阵，评估 CuTe TiledMma：QK 使用
   8×128 乘 128×token-tile，PV 使用 softmax tile 乘 V tile。
2. 将 context64/256 加入短 context 的常规 benchmark 回归，持续约束
   grouped-direct dispatch。
3. 把 partial workspace 变为可复用的显式 workspace，避免每次 decode
   分配 FP32 tensors，并为 CUDA graph/engine integration 做准备。
4. 补充 BF16 路径；保持 FP32 online softmax 与 accumulation。
5. 若后续平台开放权限，再用 Nsight Compute 对 V1c/V1d/V1e/V1f/V1g/下一版本采集
   achieved occupancy、DRAM throughput、L2 hit rate 和 warp stall reasons。
6. 完成固定 workload 的 Flash/CUTLASS 端到端 A/B 后冻结 V1g，转入 MoE
   dispatch/combine 与 grouped GEMM。

## bound 分类

> **NCU counter 权限阻塞，暂不填写 memory-bound/compute-bound 的正式分类。**
> CUDA timeline 已排除 B32 长 context 主要受 merge 或多 kernel launch 支配：
> grouped partition 占两个 kernels 的 98.4%。现有 source 指向 CTA barrier、
> shared-memory pipeline 和标量 FP32 math 三个候选原因，但 warp-stall、DRAM
> 和 L2 数据可用前不从中强行选择一个结论。
