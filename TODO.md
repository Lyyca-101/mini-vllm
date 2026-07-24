# TODO: CUDA Kernel-Focused mini-vLLM Roadmap

本项目接下来的主线不是继续做完整 vLLM clone，而是把 mini-vLLM 作为 LLM inference hot kernels 的实验平台。请求调度、KV cache、OpenAI server、GuideLLM benchmark 都保留为真实 workload 与端到端验证工具；核心产出应收束到 CUDA/Triton 算子实现、profiling、benchmark 和性能解释。

## 0. 项目定位

### 目标

- 围绕 LLM inference hot path 做 CUDA/Triton kernel 开发。
- 以真实 `Qwen3-30B-A3B-GPTQ-INT4` checkpoint 为当前整网目标，在 mini-vLLM 中补齐最小 MoE/GPTQ 网络与权重加载路径，并接入官方 vLLM 做对照。
- 用 nano-vLLM/mini-vLLM 产生真实推理形态，包括 decode step、paged KV cache、batching 和 MoE workload。
- 每个 kernel 都要有 correctness test、microbenchmark、profiling 记录和端到端解释。

### 非目标

- 不继续扩展完整 OpenAI API。
- 不继续投入 GuideLLM HTML 展示层。
- 不扩展为支持所有模型和所有量化格式；loader 范围收束到当前目标 checkpoint。
- 不把目标变成维护一个生产级 vLLM clone。
- 不为了宣称“完整支持”补齐与算子、benchmark、profiling 无关的生产功能。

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

### 1.4 Python 环境演进策略

当前先使用统一环境完成 kernel 开发和两条接入路径：

```text
/root/autodl-tmp/venvs/qwen-vllm
├── vllm                  # 官方 vLLM
├── nanovllm              # 当前 mini-vLLM 仓库，editable 安装
├── torch / triton        # reference 与 Triton kernel
└── CUDA extension tools  # 自研 CUDA kernel
```

执行约定：

- 先在 `qwen-vllm` 环境中跑通 correctness、microbenchmark、mini-vLLM 接入和官方 vLLM 接入。
- mini-vLLM 以 editable 方式接入，使源码修改直接生效；`vllm` 与 `nanovllm` 包名不冲突。
- `flash-attn` 作为 mini-vLLM 当前路径的必需依赖补齐；`tilelang` 等开始 TileLang 实验时再引入。
- 不为了环境形式提前拆分；只在官方 vLLM 与 mini-vLLM 出现实际依赖冲突，或进入可复现结果冻结阶段时，拆成两个固定环境：
  - `mini-vllm-kernels`：kernel 开发、mini-vLLM 集成和端到端验证。
  - `upstream-vllm-integration`：官方 vLLM 接入和对照实验。
- benchmark 和 profiling note 必须记录实际环境名、Python/PyTorch/Triton/CUDA 版本与 GPU 型号。

## 2. Profiling 候选: Paged Decode Attention

当前先复用 FlashAttention baseline；整网 profiling 证明 attention 是关键瓶颈后，再启动自研 kernel。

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

## 3. 第二算子主线: MoE Dispatch and Grouped GEMM

MoE 方向先用 standalone kernel/microbenchmark 固定 correctness 与性能边界，再接入目标 Qwen3-30B-A3B 整网。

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

## 4. 第一算子主线: W4A16 / INT4 Dequant GEMM

量化方向先固定真实 GPTQ layout 与 reference，再做 kernel，最后补齐目标 checkpoint 所需的最小 loader。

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
- 当前目标以外的 MoE model loader。
- GPTQ INT4 以外的 AWQ/FP8/其他 quant checkpoint loader。

Qwen3-30B-A3B-GPTQ-INT4 所需的最小 MoE/GPTQ loader 属于当前主任务；除此之外，除非某项功能直接服务于 kernel 输入、benchmark 或 profiling，否则不做。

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

- 解析真实 checkpoint 的 config、GPTQ 配置和 SafeTensors header。
- 固定单个 Qwen3 MoE Decoder Block 的算子图与 tensor shape。
- 读取代表性 GPTQ tensor 小切片，确认 nibble/zero-point 约定。
- 实现 INT4 unpack、dequant 和 W4A16 PyTorch reference。

验收：

- 第 0 层全部 tensor 能映射到具体算子。
- attention 与 expert 七类 Linear 的 packed shape 验证通过。
- GPTQ reference 能还原一个代表性 Linear，并有数值对照。

### Week 2

- 建立 W4A16 microbenchmark 与结构化输出。
- 实现第一版 fused unpack/dequant GEMM kernel。
- 覆盖 attention projection 和 expert projection 的真实 shape。
- 区分 decode small-M 与 prefill larger-M。

验收：

- correctness 对齐 PyTorch dequant + matmul reference。
- 输出 max/mean error 与 latency/bandwidth/TFLOPS。
- 获得 A800 上的 baseline 数据，不预先承诺优化百分比。

### Week 3

- 实现 Qwen3 MoE router/top-k 的 PyTorch reference。
- 实现 naive dispatch、per-expert compute、weighted combine。
- 接入 W4A16 expert Linear，记录每个 expert 的 `M_e` histogram。
- 开始 Triton/CUDA dispatch/combine 与 grouped GEMM 实验。

验收：

- `sum(M_e) = num_tokens * top_k`。
- router logits、top-k ids/weights 和 block output 分段可验证。
- 分开报告 dispatch、expert compute、combine 耗时。

### Week 4

- 在 mini-vLLM 中实现目标 checkpoint 的最小 Qwen3 MoE 模型与 GPTQ loader。
- 先跑通一个 Decoder Block，再由 Python 串接 48 层。
- 复用 FlashAttention baseline 完成单请求端到端生成。
- 将核心算子以实验开关接入 mini-vLLM，并与官方 vLLM 对照。

验收：

- checkpoint tensor 无遗漏映射。
- 单 Block 分段输出可比对，48 层能够完成短 prompt smoke test。
- 记录显存、首 token 延迟、decode TPOT 和 tokens/s。
- 根据 profiling 决定是否把自研 Paged Decode Attention 提升为下一主线。

## 9. 决策记录

- 当前目标模型：`Qwen3-30B-A3B-GPTQ-INT4`。
- 当前主线：真实 checkpoint 驱动的整网热算子开发与框架接入。
- 推理系统组件：作为 workload 和 benchmark harness。
- 首个 kernel 方向：W4A16 dequant GEMM。
- 第二 kernel 方向：MoE dispatch/combine 与 grouped GEMM。
- Attention：先复用 FlashAttention baseline，自研 Paged Decode Attention 由整网 profiling 结果决定优先级。
- 当前实验卡：A800-PCIe-80GB。
- 接入边界：实现能加载目标 checkpoint、运行单 Block/48 层并完成 benchmark 的最小路径，不宣称生产级完整支持。
