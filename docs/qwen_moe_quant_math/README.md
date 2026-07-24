# Qwen3 MoE 量化数学与 Shape 手册

## 本文解决什么问题

本目录不是模型卡摘抄，而是为后续在 nano-vLLM 中实现 Qwen3-30B-A3B MoE、W4A16/INT4 weight-only quantization、MoE dispatch/combine kernel、grouped GEMM 和 KV cache 压测准备的数学与 shape 手册。

每篇文档都围绕四个问题展开：

- 这个模块实际在算什么？
- 输入、输出、权重、临时 buffer 的张量形状是什么？
- 量化误差从哪里来？
- 后续在 nano-vLLM、CUDA kernel 或 playground 中如何验证？

## 前置知识

- PyTorch `nn.Linear` 的权重约定。
- Decoder-only Transformer 的 RMSNorm、RoPE、GQA attention、SwiGLU MLP。
- MoE top-k routing、dispatch、combine。
- 基本均匀量化、INT4 packing、GEMM 数据流。

## 核心结论

- 当前仓库的 `nanovllm/models/qwen3.py` 是 dense Qwen3 路径，不是 Qwen3 MoE 路径。
- Qwen3-30B-A3B 的 `mlp_only_layers=[]` 且 `decoder_sparse_step=1`，默认每层 FFN 都走 MoE block。
- `intermediate_size=6144` 是 dense MLP intermediate size；`moe_intermediate_size=768` 才是每个 MoE expert 的 intermediate size。
- W4A16 降低权重显存和权重带宽，但不自动降低 activation、router buffer、dispatch buffer 或 KV cache。
- active parameters 小不等于显存占用小；serving 一般仍需加载全部 experts，除非实现 expert offload、sharding 或 caching。

## 数学定义与公式

### 全局符号表

| 符号 | 含义 | Qwen3-30B-A3B 默认值 |
| --- | --- | ---: |
| `B` | batch size | 运行时决定 |
| `S` | sequence length | 运行时决定 |
| `H` | hidden size | 2048 |
| `L` | decoder layer 数 | 48 |
| `A_q` | query heads | 32 |
| `A_kv` | key/value heads | 4 |
| `D` | head dim | 128 |
| `E` | expert 数 | 128 |
| `T` | 每 token 选择的 expert 数 | 8 |
| `I_moe` | 每个 MoE expert 的 intermediate size | 768 |
| `I_dense` | dense MLP intermediate size | 6144 |
| `X` | activation matrix/tensor | 按上下文定义 |
| `W` | floating-point weight | 按模块定义 |
| `W_q` | quantized integer weight | 按量化格式定义 |
| `s` | quantization scale | 按 tensor/channel/group 定义 |
| `z` | zero-point | 对称量化常为 0 |
| `qmin/qmax` | 量化整数范围 | INT4 signed 常为 -8/7 |
| `G` | quantization group size | 实现选择 |

### Linear shape 约定

本文档所有 Linear 权重 shape 采用 PyTorch/Transformers 约定：

```text
Linear weight: [out_features, in_features]
Y = X @ W^T
```

因此：

```text
q_proj weight: [4096, 2048]
k_proj weight: [512, 2048]
v_proj weight: [512, 2048]
o_proj weight: [2048, 4096]
router weight: [128, 2048]
```

均为逻辑 shape `[out, in]`。CUDA GEMM layout、packed INT4 layout、row-major/column-major、transposed weight 是物理存储或 kernel 视角，可能与逻辑 shape 不同，必须单独说明。

## 张量形状

Qwen3-30B-A3B 的关键 shape：

| 张量 | 逻辑 shape | 说明 |
| --- | ---: | --- |
| hidden states | `[B, S, 2048]` | decoder block 输入输出 |
| q_proj weight | `[4096, 2048]` | `4096 = A_q * D = 32 * 128` |
| k_proj weight | `[512, 2048]` | `512 = A_kv * D = 4 * 128` |
| v_proj weight | `[512, 2048]` | `512 = A_kv * D = 4 * 128` |
| o_proj weight | `[2048, 4096]` | attention output projection |
| router weight | `[128, 2048]` | `E = 128` |
| gate_up_proj | `[128, 1536, 2048]` | `1536 = 2 * I_moe = 2 * 768` |
| down_proj | `[128, 2048, 768]` | expert down projection |

## 与 Qwen3-30B-A3B 的对应关系

阅读路线：

1. 先读 [01_qwen3_moe_architecture.md](./01_qwen3_moe_architecture.md)，理解 Qwen3 MoE forward、shape、dense MLP 和 sparse MoE 的区别。
2. 再读 [02_quantization_basics.md](./02_quantization_basics.md) 与 [03_llm_ptq_methods.md](./03_llm_ptq_methods.md)，理解 W4A16/INT4、PTQ 目标函数和误差来源。
3. 最后读 [04_quantized_moe_math.md](./04_quantized_moe_math.md)、[05_kernel_math_and_shapes.md](./05_kernel_math_and_shapes.md)、[06_validation_metrics.md](./06_validation_metrics.md)，把 routing、dispatch、grouped GEMM、KV cache 压测和验证指标串起来。
4. 准备编码时读 [07_implementation_roadmap.md](./07_implementation_roadmap.md)。
5. 对照本地真实 GPTQ checkpoint 时读 [08_real_checkpoint_block_spec.md](./08_real_checkpoint_block_spec.md)。
6. 查来源时读 [sources.md](./sources.md)。

## 实现落点

> 实现落点：
> - 对应模块：未来的 `Qwen3MoeModel`、`Qwen3MoeDecoderLayer`、`Qwen3MoeSparseMoeBlock`、`Qwen3MoeTopKRouter`、`Qwen3MoeExperts`。
> - 对应张量：router logits、top-k ids/weights、expert gate/up/down weights、packed INT4 weights、scale/zero-point、KV cache。
> - 对应 kernel：W4A16 QuantLinear、MoE dispatch/combine、grouped GEMM、paged attention/KV cache 压测。
> - 验证方式：先 BF16 对齐 Transformers，再逐层比较量化误差、top-k 一致率、MoE block 输出误差、端到端短 prompt。

## 常见错误

- 把 active parameters 当作显存占用。
- 把 dense `intermediate_size=6144` 当作 MoE expert intermediate。
- 用 Q heads 计算 KV cache；GQA 下 KV cache 应使用 `A_kv`。
- 认为 W4A16 权重量化会自动减少 KV cache。
- 只比较最终 output error，忽略 router top-k id 的离散变化。
- 假设所有 expert token 数相同；实际 grouped GEMM shape 是动态且不均衡的。
- 混淆逻辑 weight shape 和 CUDA kernel 物理 layout。

## 最小验证方法

- 文档自查：每篇是否有公式、shape、实现落点、最小验证方法。
- 公式自查：所有 Linear 是否遵守 `[out, in]` 与 `Y = X @ W^T`。
- Qwen3-30B-A3B 自查：`I_dense=6144` 与 `I_moe=768` 是否始终区分。
- 实现前自查：是否先有 BF16 MoE reference，再逐步引入 W4A16。

## 常见误区检查

- 不要把 active parameters 误写成显存占用。
- 不要把 `intermediate_size=6144` 误写成 MoE expert intermediate。
- 不要用 Q heads 计算 KV cache，GQA 下应使用 KV heads。
- 不要把 W4A16 权重量化写成会自动减少 KV cache。
- 不要把 router top-k 误差当成普通连续数值误差；top-k id 变化是离散结构变化。
- 不要假设所有 expert token 数相同；实际 grouped GEMM shape 是动态且不均衡的。
- 不要把逻辑 weight shape 和 CUDA kernel 物理 layout 混为一谈。

## 参考来源

集中见 [sources.md](./sources.md)。模型 shape 优先参考 Qwen 官方博客、Qwen3-30B-A3B HF config 和 Transformers Qwen3 MoE 实现；量化方法优先参考原论文和主流工程文档。
