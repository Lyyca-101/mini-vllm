# Qwen3-MoE Router CUDA/CuTe 接口设计

## 状态

本文固定 Router 的 correctness contract、公开接口、kernel 边界和 benchmark
方法。设计阶段最初处于无卡环境；GPU 恢复后已在 A800 上完成 CUTLASS/CUDA
V0/V1 的编译、正确性回归、分阶段 benchmark 和正式 baseline。

已经完成：

- 与本地 Qwen3-30B-A3B-GPTQ-Int4 checkpoint 配置对齐的 PyTorch reference。
- 独立 argsort oracle、top-k set/order 一致性指标和 CPU tests。
- GPU benchmark CLI、case manifest 和结构化结果 schema。
- CUTLASS SM80 FP16 Tensor Core Router GEMM，FP32 accumulate、FP16 logits。
- V0 串行 top-k baseline 和 V1 两级 warp-parallel top-k。
- full/GEMM/top-k 三个独立 launcher、CUDA tests 和 A800 V0/V1 baseline。

下一步：

- 将 Router V1 接入 dispatch 热路径并验证 metadata 契约。
- 运行单 Decoder Block 分段对齐，测量 Router 对 Block 延迟的实际贡献。
- 仅在端到端数据证明必要时，再评估 GEMM epilogue 融合或 direct-dot kernel。

## 真实语义

本地 checkpoint 固定：

```text
hidden_size = 2048
num_experts = 128
num_experts_per_tok = 8
norm_topk_prob = true
router weight dtype = FP16
```

Reference 与 Transformers `Qwen3MoeTopKRouter` 的顺序一致：

```text
logits_fp16 = linear(hidden_states_fp16, router_weight_fp16)
probs_fp32 = softmax(logits_fp16, dtype=FP32, dim=-1)
selected_probs_fp32, expert_ids = topk(probs_fp32, k=8)
selected_probs_fp32 /= sum(selected_probs_fp32)
router_weights_fp16 = cast(selected_probs_fp32, FP16)
```

输出契约：

```text
router_logits   [T, 128] FP16/BF16
router_weights  [T,   8] FP16/BF16
expert_ids      [T,   8] INT64 reference / INT32 CUDA target
```

保留 `router_logits` 用于单 Block 对齐；dispatch 热路径只消费
`router_weights` 和 `expert_ids`。

## Python 公开接口

当前 reference：

```python
moe_router_reference(
    hidden_states: Tensor[T, 2048],
    router_weight: Tensor[128, 2048],
    top_k: int = 8,
    normalize_topk: bool = True,
) -> MoeRouterOutput
```

未来 CUDA 入口保持相同张量语义：

```python
cutlass_moe_router(
    hidden_states: Tensor[T, 2048],
    router_weight: Tensor[128, 2048],
) -> MoeRouterOutput
```

CUDA 公开入口第一版只支持 contiguous CUDA FP16、`H=2048`、`E=128`、
`top_k=8` 和 `normalize_topk=true`。不满足契约时明确报错，不静默回退。

## C++ 与 launcher 边界

建议 Torch binding：

```cpp
std::vector<torch::Tensor> cutlass_moe_router_op(
    torch::Tensor hidden_states,
    torch::Tensor router_weight);
```

建议 CUDA launcher：

```cpp
extern "C" int cutlass_moe_router_launch(
    const void* hidden_states,
    const void* router_weight,
    void* router_logits,
    void* router_weights,
    int32_t* expert_ids,
    int64_t num_tokens,
    void* stream);
```

Wrapper 分配输出、验证 shape/dtype/device/contiguity 并使用 current CUDA
stream；launcher 不分配内存、不触发 host synchronization。实际 binding 还暴露
`moe_router_gemm` 和 `moe_router_topk` 两个内部入口，使两阶段可以单独计时；
公开 Python API 仍只暴露完整 `cutlass_moe_router`，避免把中间接口当成稳定
推理契约。

## A800 PyTorch CUDA baseline

环境：

- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- base commit：`6c52a7e7379d25f7c2f4b00ff0fd78c2e43f62a3`
- warmup：20
- samples：100 CUDA Event measurements

| T | P50 (ms) | TFLOPS | top-k set match | top-k order match |
|---:|---:|---:|---:|---:|
| 1 | 0.089088 | 0.0058 | 1.000000 | 1.000000 |
| 4 | 0.091136 | 0.0225 | 1.000000 | 1.000000 |
| 16 | 0.097280 | 0.0851 | 1.000000 | 1.000000 |
| 128 | 0.094208 | 0.7059 | 1.000000 | 0.968750 |
| 512 | 0.094208 | 2.8145 | 1.000000 | 0.974609 |
| 2048 | 0.096256 | 11.0539 | 1.000000 | 0.970703 |
| 4096 | 0.112640 | 18.8967 | 1.000000 | 0.974121 |

全部 case 的 selected weights max/mean absolute error 都为 0，top-k set match
均为 1。T>=128 的 order match 小于 1 来自 FP16 相同分数的 tie：
`torch.topk` 与 stable argsort 选择相同 expert 集合和相同 weights，但未承诺
相同 tie 顺序，因此不作为 correctness failure。

P50 在 T=1--2048 基本保持约 0.09--0.10 ms，说明 PyTorch baseline 的
small/medium-T Router 明显包含固定 launch/dispatch 开销；T=4096 才上升到
0.112640 ms。该结论是阶段耗时事实，不构成 memory-bound/compute-bound 分类。

原始结果位于
`results/moe_router_pytorch_a800.json`。

## V0 kernel 划分

V0 优先保持数值和阶段可测性，使用两个阶段：

1. CUTLASS/CuTe FP16 GEMM：`[T,2048] x [2048,128]`，输出 FP16 logits。
2. 一行一个 CTA 的 CUDA reduction：
   - 128 个 logits 转 FP32；
   - max reduction；
   - exp/sum reduction；
   - 维护 top-8；
   - selected weights 归一化并转 FP16；
   - 写出 INT32 expert IDs。

128 experts 可以由一个 CTA 覆盖。V0 不在 GEMM epilogue 中融合 top-k，使
GEMM 与 routing reduction 能独立计时和定位误差。

后续只有在 V0 数据证明 logits 写回/重读或 launch overhead 显著时，才评估：

- Router GEMM epilogue 与 softmax/top-k 融合。
- decode small-T 的 persistent/direct-dot kernel。
- 将 Router 输出直接接入 dispatch，减少 metadata 转换和中间 launch。

## A800 CUTLASS/CUDA V0 baseline

环境与 PyTorch baseline 相同；base commit 为
`ec912cd90ea74a419d270a00ed6c13bd4e89e117`，工作区包含本 V0 未提交改动。
每个阶段使用 20 次 warmup 和 100 次 CUDA Event samples。下表使用 P50：

| T | PyTorch full (ms) | CUTLASS GEMM (ms) | CUDA top-k (ms) | CUTLASS full (ms) | full speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.095232 | 0.029696 | 0.034816 | 0.055296 | 1.722x |
| 4 | 0.098304 | 0.029696 | 0.034816 | 0.056320 | 1.745x |
| 16 | 0.103424 | 0.030720 | 0.034816 | 0.057344 | 1.804x |
| 128 | 0.100352 | 0.032768 | 0.035840 | 0.059392 | 1.690x |
| 512 | 0.100352 | 0.032768 | 0.037888 | 0.061440 | 1.633x |
| 2048 | 0.102400 | 0.032768 | 0.066560 | 0.090112 | 1.136x |
| 4096 | 0.113664 | 0.032768 | 0.100352 | 0.124928 | 0.910x |

`T<=512` 的 full path 比 PyTorch 快 1.63--1.80 倍；`T=2048` 的优势缩小，
`T=4096` 已慢于 PyTorch。分阶段数据表明 GEMM P50 在大多数 case 约为
0.030--0.033 ms，而一-token/CTA kernel 中由 thread 0 执行的 8 次串行 expert
扫描随 token 数增长到 0.100352 ms。因此下一轮优先并行化 top-k，而不是继续
调整 GEMM tile。

全部 case 的 CUDA routing stage 相对自身 CUTLASS logits 的 stable argsort
oracle 均达到 set/order match 1.0。相对 PyTorch GEMM 的端到端 top-k set match
最低为 0.998047；这是 FP16 GEMM 不同累加顺序在 top-k 边界造成的选择差异，
不是 routing reduction 错误。logits max absolute error 不超过 0.0078125，
routing-stage weights max absolute error 不超过 0.0001221。

实现过程中发现并修复了 max reduction 后共享数组复用造成的 warp race；
回归测试用同一 4096-token 输入连续运行 10 次，错误 token 数均为 0。

原始结构化结果位于
`results/moe_router_cutlass_v0_a800.json`。组件阶段单独测量时包含各自输出
allocation/launch，其 P50 不要求严格相加等于 full P50。

## V1 warp-parallel top-k

V1 保持 GEMM 不变，只替换 routing stage。128 threads 分成 4 个 warp：

1. 每个 warp 对自己的 32 个 logits 重复执行 8 次 shuffle argmax，产生局部
   top-8；相同 logit 始终选择较小 expert id。
2. warp 0 对共享内存中的 32 个候选再次执行 8 次 shuffle argmax，得到全局
   top-8。
3. 只对 selected logits 计算 FP32 exponent 和归一化权重。

最后一步与 reference 代数等价：

```text
softmax(logit_i) / sum_{j in topk}(softmax(logit_j))
= exp(logit_i - max_topk) / sum_{j in topk}(exp(logit_j - max_topk))
```

因此无需计算和写入 128 个完整 softmax probabilities，也移除了 V0 的 CTA
max/sum reductions 和 thread 0 的 `128 x 8` 串行扫描。

## A800 CUTLASS/CUDA V1 baseline

base commit 为 `82f981a2f20f66bfb01c3b278dbabfabd09c7e7c`，工作区包含
V1 未提交改动。V0/V1 都使用 20 次 warmup 和 100 次 CUDA Event samples；
下表为同形状 P50：

| T | V0 top-k (ms) | V1 top-k (ms) | top-k speedup | V0 full (ms) | V1 full (ms) | full speedup | V1 / PyTorch |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.034816 | 0.020480 | 1.700x | 0.055296 | 0.037888 | 1.459x | 2.446x |
| 4 | 0.034816 | 0.020480 | 1.700x | 0.056320 | 0.038912 | 1.447x | 2.447x |
| 16 | 0.034816 | 0.020480 | 1.700x | 0.057344 | 0.038912 | 1.474x | 2.605x |
| 128 | 0.035840 | 0.020992 | 1.707x | 0.059392 | 0.041984 | 1.415x | 2.341x |
| 512 | 0.037888 | 0.021504 | 1.762x | 0.061440 | 0.041984 | 1.463x | 2.341x |
| 2048 | 0.066560 | 0.026624 | 2.500x | 0.090112 | 0.050176 | 1.796x | 1.980x |
| 4096 | 0.100352 | 0.034816 | 2.882x | 0.124928 | 0.059392 | 2.103x | 1.897x |

V1 消除了 V0 在大 token 数下的串行 top-k 扩展问题。top-k speedup 为
1.70--2.88 倍，full speedup 为 1.42--2.10 倍；所有 case 的 V1 full path
均快于同轮 PyTorch reference，范围为 1.90--2.61 倍。没有 NCU counters，
因此不把 V1 正式分类为 memory-bound 或 compute-bound。

正确性结果：

- routing stage 相对自身 CUTLASS logits 的 set/order match 均为 1.0。
- 相对 PyTorch GEMM 的端到端 top-k set match 最低为 0.998047。
- routing weights max absolute error 不超过 0.0001221。
- 同一 4096-token 输入连续 10 次 launch，expert ids 和 weights 逐元素一致。
- Compute Sanitizer racecheck：0 hazards、0 errors、0 warnings。

独立 nvcc/ptxas resource check 显示 top-k kernel 使用 36 registers/thread、
256 bytes static shared memory、0 spill；CUTLASS GEMM kernel 使用 142
registers/thread。该数据是编译资源信息，不代替硬件 counter profiling。

原始结构化结果位于
`results/moe_router_cutlass_v1_a800.json`。

## Top-k correctness

非 tie 输入要求：

- top-k set match rate = 1.0；
- top-k order match rate = 1.0；
- router weights 满足 dtype tolerance；
- 每 token selected weights 之和约等于 1。

浮点完全相等的边界 tie 不依赖 PyTorch `topk` 的未承诺排序。CUDA kernel
应提供确定性 tie-break（建议 expert id 较小者优先），测试分别报告 set 与
order，避免把集合正确但顺序不同混为数值错误。

## Benchmark

无卡可检查 case manifest：

```bash
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_router.py --list-cases
```

运行 PyTorch 和 CUTLASS/CUDA 四阶段 baseline：

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_router.py \
  --phase pytorch cutlass_gemm cutlass_topk cutlass_full \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_router_cutlass_v1_a800.json
```

默认覆盖 `T=1,4,16,128,512,2048,4096`，同时包含 decode small-T 与
prefill/larger-batch 形状。Synthetic weight 使用 `std=0.0625`；本地
layer-0 Router weight 实测 `std=0.061392`，避免用 `N(0,1)` 造成不真实的
softmax 饱和和大量数值 tie。当前 `tflops` 只按 Router GEMM FLOPs 计算；
`bandwidth_gb_per_s` 保持 `null`，不虚构实际 DRAM 流量。
