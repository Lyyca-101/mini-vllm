# TODO: CUDA Kernel-Focused mini-vLLM Roadmap

本项目接下来的主线不是继续做完整 vLLM clone，而是把 mini-vLLM 作为 LLM inference hot kernels 的实验平台。请求调度、KV cache、OpenAI server、GuideLLM benchmark 都保留为真实 workload 与端到端验证工具；核心产出应收束到 CUDA/Triton 算子实现、profiling、benchmark 和性能解释。

## 0. 项目定位

### 目标

- 围绕 LLM inference hot path 做 CUDA/Triton kernel 开发。
- 用 nano-vLLM/mini-vLLM 产生真实推理形态，包括 decode step、paged KV cache、batching、MoE-like workload。
- 每个 kernel 都要有 correctness test、microbenchmark、profiling 记录和端到端解释。

### 非目标

- 不继续扩展完整 OpenAI API。
- 不继续投入 GuideLLM HTML 展示层。
- 不追求完整支持所有模型 loader / quant checkpoint。
- 不把目标变成维护一个生产级 vLLM clone。
- 不在没有明确 kernel 目标前盲目接入 Qwen3-30B-A3B 完整模型。

### 当前已有基础

- Offline benchmark: `bench.py`, `bench_sweep.py`, `bench_mixed.py`
- OpenAI-compatible serving path: `serve.py`
- GuideLLM streaming benchmark: `scripts/run_guidellm_streaming_bench.sh`
- AutoDL deployment workflow: `scripts/autodl_bootstrap.sh`, `scripts/autodl_smoke_test.sh`, `docs/autodl_quickstart.md`
- Resume material: `docs/resume_nanovllm_material.md`

## 1. 实验目录与基建

### 1.1 建立 kernel playground 目录

建议新增：

```text
kernels/
  attention/
  moe/
  quant_gemm/
benchmarks/
  kernel_bench/
docs/
  kernel_notes/
```

目录职责：

- `kernels/attention/`: paged/decode attention kernel。
- `kernels/moe/`: MoE dispatch、expert grouping、combine、grouped GEMM 实验。
- `kernels/quant_gemm/`: W4A16 / INT4 dequant GEMM 实验。
- `benchmarks/kernel_bench/`: standalone microbenchmarks。
- `docs/kernel_notes/`: profiling 记录、性能模型、阶段总结。

验收：

- 每个目录有简短 README，说明目标和运行入口。
- 不影响现有 `bench.py` 和 `serve.py`。

### 1.2 统一 benchmark 输出格式

为 kernel microbenchmark 统一输出 JSON/CSV 字段：

```text
kernel_name
case_name
dtype
shape
warmup_iters
bench_iters
latency_avg_ms
latency_p50_ms
latency_p90_ms
latency_p99_ms
throughput_tokens_per_s
bandwidth_gb_per_s
tflops
device_name
torch_version
cuda_version
git_commit
```

验收：

- 每个 microbenchmark 至少支持 `--json-out`。
- 空 GPU / CUDA 不可用时给出清晰错误，不静默跳过。

### 1.3 Profiling 规范

每个 kernel 优化都至少记录：

- baseline 实现。
- optimized 实现。
- 输入 shape。
- GPU 型号。
- Nsight Compute 关键指标：
  - achieved occupancy
  - dram throughput
  - L2 hit rate
  - register count
  - shared memory usage
  - warp stall reason
- 结论：memory-bound / compute-bound / launch-bound / dispatch-bound。

验收：

- 每个阶段在 `docs/kernel_notes/` 写一篇短报告。

## 2. 主线 A: Paged Decode Attention

这是最贴近 mini-vLLM 当前推理路径的第一主线。

### 2.1 Baseline: decode attention shape 复现

目标：

- 从当前 nano-vLLM 的 decode 路径抽象出最小输入：
  - query: `[num_seqs, num_q_heads, head_dim]`
  - paged key cache
  - paged value cache
  - block table
  - context lengths
  - num_kv_heads
  - head_dim
- 支持 GQA：`num_q_heads / num_kv_heads > 1`。

测试 shape：

```text
num_q_heads = 32
num_kv_heads = 4
head_dim = 128
block_size = 16
context_len = 128, 512, 2048, 8192
batch = 1, 4, 8, 16, 32
dtype = fp16 / bf16
```

验收：

- PyTorch reference correctness 通过。
- 输出最大误差和平均误差。
- 支持随机 block table，不只测试连续 KV。

### 2.2 Triton/CUDA decode attention kernel

目标：

- 实现单 token decode attention。
- 支持 paged KV cache 读取。
- 支持 causal decode 场景下的全历史 attention。
- 支持 GQA head mapping。

重点优化方向：

- KV cache 访存合并。
- block table 索引开销。
- softmax 数值稳定性。
- head_dim=128 的向量化加载。
- batch/head 维度并行策略。

验收：

- correctness 对齐 PyTorch reference。
- microbenchmark 覆盖 batch/context/head shape。
- 至少在一张 GPU 上完成 Nsight Compute profiling。

### 2.3 接入 mini-vLLM 实验路径

目标：

- 不要求完全替换生产路径。
- 先增加可切换实验开关，例如环境变量或 config flag。
- 对比原路径与实验 kernel 的 offline throughput / TPOT。

验收：

- `bench.py` 能跑原路径和实验路径。
- 输出 kernel 版本信息。
- 端到端结果不只看 tokens/s，还解释 step time 和 TPOT 变化。

## 3. 主线 B: MoE Dispatch and Grouped GEMM

MoE 方向不先追求完整加载 Qwen3-30B-A3B，而是先做 standalone kernel/microbenchmark。

### 3.1 Qwen3-MoE shape simulator

使用 Qwen3-30B-A3B 的结构参数模拟 workload：

```text
hidden_size = 2048
num_experts = 128
top_k = 8
expert_intermediate = 768
num_layers = 48
num_tokens = 128, 512, 2048, 4096
```

需要生成：

- router top-k expert ids。
- router top-k weights。
- token hidden states。
- expert weights:
  - gate_proj / up_proj
  - down_proj

验收：

- 能生成 deterministic synthetic workload。
- 能模拟均匀路由和 skewed routing 两类分布。
- 输出每个 expert token count histogram。

### 3.2 Token dispatch / combine baseline

目标：

- 实现 naive Python/PyTorch baseline。
- 实现 Triton/CUDA dispatch kernel：
  - token 按 expert 分桶。
  - 写出 expert-local token buffer。
  - 记录反向 combine index。
- 实现 combine kernel：
  - expert 输出按原 token 聚合。
  - 乘 router weight。
  - top-k 多 expert 累加。

验收：

- correctness 对齐 naive baseline。
- benchmark dispatch、expert compute、combine 三段耗时。
- 输出不同 routing skew 下的性能变化。

### 3.3 Grouped GEMM / expert GEMM 实验

目标：

- 先实现 naive per-expert GEMM loop。
- 再对比 grouped GEMM 思路。
- 分析小 batch expert GEMM 的 launch overhead 与 occupancy。

重点问题：

- token count 很小的 expert 是否值得单独 GEMM。
- 是否需要 expert packing。
- dispatch 开销和 GEMM 开销的比例。
- top-k=8 时 combine bandwidth 压力。

验收：

- 得到 `num_tokens x routing_distribution` 的性能曲线。
- 明确什么时候瓶颈是 dispatch/combine，什么时候是 GEMM。
- 形成一篇 MoE kernel note。

## 4. 主线 C: W4A16 / INT4 Dequant GEMM

量化方向先做 kernel，不先做完整 AWQ/GPTQ loader。

### 4.1 INT4 packed weight format

目标：

- 定义最小 packed INT4 layout。
- 支持 group-wise scale。
- 支持 FP16/BF16 activation。
- 输出 FP16/BF16。

建议参数：

```text
M = 1, 8, 16, 64, 128
N = 2048, 4096, 8192
K = 2048, 4096, 8192
group_size = 64, 128
```

验收：

- pack/unpack correctness。
- reference: dequant to fp16 then torch.matmul。

### 4.2 Dequant + GEMM fusion kernel

目标：

- 在 kernel 内完成 INT4 unpack、scale、matmul。
- 首轮不追求极致性能，先跑通正确性。
- 后续优化 memory layout、tile size、vectorized load。

验收：

- correctness 对齐 reference。
- benchmark 对比：
  - torch dequant + matmul
  - fused dequant GEMM
- 输出不同 M/N/K/group_size 的性能表。

### 4.3 和 LLM shape 对齐

重点 shape：

- Attention projection:
  - q_proj: `(4096, 2048)`
  - k_proj/v_proj: `(512, 2048)`
  - o_proj: `(2048, 4096)`
- MoE expert:
  - gate/up: `(768, 2048)`
  - down: `(2048, 768)`

验收：

- benchmark 覆盖 attention projection 和 MoE expert projection。
- 明确 small-M decode GEMM 与 larger-M prefill GEMM 的差异。

## 5. 与现有 mini-vLLM 的关系

### 5.1 保留现有推理系统能力

保留：

- scheduler / mixed batching。
- paged KV cache。
- offline benchmark。
- OpenAI-compatible server。
- SSE streaming。
- GuideLLM scripts。

使用方式：

- 作为真实 workload generator。
- 作为端到端对比入口。
- 作为简历中“理解推理系统上下文”的支撑。

### 5.2 不继续横向扩功能

暂缓：

- chat completions。
- tool calling。
- 多模型 server。
- prefix cache 深入扩展。
- speculative decoding。
- 完整 MoE model loader。
- 完整 quant checkpoint loader。

除非某项功能直接服务于 kernel 输入、benchmark 或 profiling，否则不做。

## 6. AutoDL / 硬件实验计划

### 6.1 本地 RTX 3050

用途：

- correctness。
- 小 shape 调试。
- 脚本验证。
- smoke benchmark。

不适合：

- 大模型 MoE。
- 高并发 serving。
- 大规模 Nsight profile。

### 6.2 AutoDL A100-40GB

用途：

- kernel profiling。
- GuideLLM benchmark。
- medium shape attention / MoE / quant GEMM。
- 简历可复现实验数据。

推荐流程：

```bash
scripts/autodl_bootstrap.sh
scripts/autodl_smoke_test.sh
scripts/run_guidellm_streaming_bench.sh \
  --model /root/autodl-tmp/huggingface/Qwen3-0.6B \
  --out-dir guidellm-report \
  --streams 1,2,4,8,16 \
  --requests 32 \
  --prompt-tokens 128 \
  --output-tokens 64
```

### 6.3 A800/H20

用途：

- 大显存压力测试。
- MoE 更大 shape。
- 32K context / batch 更高的 PagedAttention。
- 最终报告数据。

原则：

- 先在 A100 上跑通脚本和 correctness。
- 再上更贵 GPU 做短时 benchmark。
- 上机前准备完整命令，跑完立即打包结果并关机。

## 7. 简历与产出映射

### 7.1 简历主线表达

推荐定位：

```text
基于 mini-vLLM 构建 LLM inference CUDA kernel 优化实验平台，围绕 PagedAttention decode、MoE dispatch/grouped GEMM、INT4 dequant GEMM 等 hot kernels 完成实现、benchmark 与 Nsight Compute 性能分析。
```

### 7.2 可量化产出

每条 kernel 线至少沉淀：

- 一个 kernel 实现。
- 一个 correctness test。
- 一个 benchmark table。
- 一份 profiling note。
- 一个端到端或 workload-level 解释。

### 7.3 简历措辞边界

可以说：

- 实现/优化了某个 kernel。
- 构建了 benchmark harness。
- 分析了 memory bandwidth / occupancy / launch overhead。
- 在 A100/RTX 3050 上完成实验。

不要说：

- 完整实现生产级 vLLM。
- 完整支持 Qwen3-30B-A3B。
- 完整实现 AWQ/GPTQ serving stack。
- 没有数据支撑的吞吐提升百分比。

## 8. 近期执行顺序

### Week 1

- 建立 `kernels/`、`benchmarks/kernel_bench/`、`docs/kernel_notes/`。
- 写 kernel benchmark 公共工具。
- 写 PagedAttention decode reference。
- 定义 JSON 输出字段。

验收：

- 本地能跑 attention reference correctness。
- benchmark 能输出 JSON。

### Week 2

- 实现第一个 Triton/CUDA decode attention kernel。
- 支持 GQA + block table。
- 做 RTX 3050 correctness 与小规模 benchmark。

验收：

- 对齐 PyTorch reference。
- 得到 context_len/batch 扫描结果。

### Week 3

- 上 A100 跑 PagedAttention profiling。
- 写第一篇 `docs/kernel_notes/paged_decode_attention.md`。
- 初步接入 `bench.py` 实验路径。

验收：

- 有 Nsight Compute 指标。
- 能解释瓶颈。
- 有端到端 TPOT 或 step time 对比。

### Week 4

- 开始 MoE dispatch simulator。
- 实现 naive dispatch/combine。
- 生成 routing histogram。

验收：

- MoE synthetic workload 可复现。
- naive baseline correctness 通过。
- 有第一版 dispatch/combine benchmark。

## 9. 决策记录

- 当前主线：CUDA/Triton kernel 开发。
- 推理系统组件：作为 workload 和 benchmark harness。
- 首个 kernel：Paged decode attention。
- 第二 kernel 方向：MoE dispatch/grouped GEMM。
- 第三 kernel 方向：W4A16 dequant GEMM。
- 首选大卡：A100-PCIe-40GB。
- 大模型 Qwen3-30B-A3B：暂时作为 MoE shape 参考，不作为近期完整接入目标。
