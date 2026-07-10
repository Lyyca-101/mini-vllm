# nano-vLLM 实现路线图

## 本文解决什么问题

本文把前面数学和 shape 手册映射到 nano-vLLM 的代码实现顺序，明确当前 dense Qwen3 与 Qwen3 MoE 的结构差异、需要新增哪些模块、权重加载要处理哪些张量、为什么不建议一开始直接写 fused INT4 MoE kernel。

## 前置知识

- 当前仓库 `nanovllm/models/qwen3.py` 的 dense Qwen3 结构。
- Qwen3 MoE forward、router、expert shape。
- W4A16 QuantLinear、dispatch/combine、grouped GEMM。

## 核心结论

- 当前 `nanovllm/models/qwen3.py` 是 dense Qwen3，不包含 `qwen3_moe` 架构。
- 第一阶段目标应是 BF16 MoE forward 对齐 Transformers，而不是直接写 fused INT4 MoE kernel。
- 第二阶段再引入 W4A16 QuantLinear，最后才做 grouped GEMM 和 fused dispatch/dequant/combine。

## 数学定义与公式

Dense Qwen3 MLP：

```text
gate_up = X @ W_gate_up^T
gate, up = chunk(gate_up, 2)
Y = down(silu(gate) * up)
```

Qwen3 MoE FFN：

```text
router_logits = X_flat @ W_router^T
routing_weights, selected_experts = topk(softmax(router_logits), k=T)

for token i:
    for slot j in top-k:
        e = selected_experts[i, j]
        y_i += routing_weights[i, j] * Expert_e(x_i)
```

W4A16 expert：

```text
W_hat_e[g, :] = s_{e,g} * (W_q_{e,g} - z_{e,g})
Y_e = X_e @ W_hat_e^T
```

## 张量形状

| 模块 | 当前 dense Qwen3 | 目标 Qwen3 MoE |
| --- | ---: | ---: |
| Attention q/k/v/o | 已有 Qwen3Attention | 可复用/扩展 Qwen3MoeAttention |
| Dense MLP gate_up | `[2*6144, 2048]` | 默认不用于 MoE 层 |
| Router | 无 | `[128, 2048]` |
| Expert gate_up | 无 | `[128, 1536, 2048]` |
| Expert down | 无 | `[128, 2048, 768]` |
| Top-k ids | 无 | `[B*S, 8]` |
| Top-k weights | 无 | `[B*S, 8]` |

## 与 Qwen3-30B-A3B 的对应关系

需要新增模块建议：

- `Qwen3MoeModel`
- `Qwen3MoeDecoderLayer`
- `Qwen3MoeSparseMoeBlock`
- `Qwen3MoeTopKRouter`
- `Qwen3MoeExperts`
- `QuantLinearW4A16`
- `QuantMoeExpertsW4A16`

权重加载需要处理：

- dense attention linear：`q_proj`、`k_proj`、`v_proj`、`o_proj`。
- router gate 权重：`router.weight` 或 Transformers 中 `gate.weight`。
- expert fused `gate_up_proj`：`[E, 2*I_moe, H]`。
- expert `down_proj`：`[E, H, I_moe]`。
- quantized weight：packed INT4 layout。
- quant metadata：scale、zero-point、group size、pack order。
- tensor parallel/专家并行时的 sharding 规则。

## 实现落点

> 实现落点：
> - 对应模块：`nanovllm/models/qwen3_moe.py`、`nanovllm/layers/linear.py` 的 quantized 扩展、未来 `kernels/moe/` 与 `kernels/quant_gemm/` playground。
> - 对应张量：router logits、top-k ids/weights、expert weights、packed INT4 weights、dispatch/combine buffers。
> - 对应 kernel：先 PyTorch reference，再 QuantLinear W4A16，再 grouped GEMM，再 fused dispatch/dequant/grouped GEMM/combine。
> - 验证方式：Transformers BF16 对齐、QuantLinear unit test、MoE block test、kernel microbenchmark、serving KV cache 压测。

## 常见错误

- 一开始直接写 fused INT4 MoE kernel，导致 router、loader、shape、reference 都没有稳定基线。
- 在没有 BF16 MoE 对齐前调试量化误差。
- 忽略 `gate_up_proj` 的 fused layout。
- 把 `intermediate_size=6144` 用到 MoE expert。
- 没有保存 top-k ids/weights，导致 dispatch/combine bug 难定位。
- 只测 batch=1，不测 skewed expert load。

## 最小验证方法

Milestone checklist：

1. BF16 MoE forward：
   - 实现 `Qwen3MoeTopKRouter`。
   - 实现 naive `Qwen3MoeExperts` loop。
   - 对齐 Transformers router logits、top-k ids、MoE output。

2. Naive per-expert PyTorch routing：
   - 生成 `tokens_by_expert`。
   - 用 `index_add_` combine。
   - 验证 `sum(N_e) = B*S*T`。

3. W4A16 QuantLinear：
   - 支持 per-group INT4 weight。
   - 支持 signed/unsigned INT4 明确配置。
   - 验证 q/k/v/o、gate_up、down 代表性 shape。

4. Quantized expert forward：
   - gate_up 和 down 分别替换为 QuantLinear。
   - router 保留 BF16/FP16。
   - 检查 per-expert output error 和 combined output error。

5. Grouped GEMM：
   - 输入 `X_e`、expert offsets、expert weight pointer。
   - 覆盖 uniform/skewed routing。
   - 记录 `N_e` histogram。

6. Fused dispatch/dequant/grouped GEMM/combine：
   - 在 reference 稳定后再做。
   - 每次融合只替换一个阶段，保留对照路径。

7. Serving scheduler / KV cache 压测：
   - 4K/8K/16K/32K prompt。
   - `B=1` 起步，再增加并发。
   - 记录 peak memory、tokens/s、prefill/decode latency。

## 参考来源

集中见 [sources.md](./sources.md)：nano-vLLM 当前 `qwen3.py`、Transformers Qwen3Moe implementation、vLLM quantization/fused MoE docs、Qwen3 HF config。
