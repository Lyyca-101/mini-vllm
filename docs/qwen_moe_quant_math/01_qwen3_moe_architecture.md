# Qwen3-30B-A3B MoE Forward 数学

## 本文解决什么问题

本文回答 Qwen3-30B-A3B 的 decoder-only MoE forward 实际在算什么，关键权重和临时张量 shape 是什么，MoE routing 会引入哪些误差敏感点，以及后续如何在 nano-vLLM 中验证 BF16 MoE reference。

## 前置知识

- Decoder-only causal LM。
- RMSNorm、RoPE、GQA attention。
- PyTorch Linear 权重采用 `[out_features, in_features]`。
- MoE top-k routing、SwiGLU expert、weighted combine。

## 核心结论

- Qwen3-30B-A3B 是 decoder-only causal LM，每层由 attention 和 MoE FFN 组成。
- `mlp_only_layers=[]` 且 `decoder_sparse_step=1`，因此默认每层 FFN 都使用 sparse MoE block。
- `intermediate_size=6144` 是 dense MLP intermediate size；MoE expert 使用 `moe_intermediate_size=768`。
- 每个 token 路由到 `T=8` 个 experts，serving 仍需加载全部 `E=128` 个 experts，除非实现 offload/sharding/caching。

## 数学定义与公式

设输入 token ids 为 `input_ids: [B, S]`，embedding 后：

```text
X_0 = Embedding(input_ids)
X_0: [B, S, H]
H = 2048
```

第 `l` 层 decoder block 的高层伪代码：

```text
for layer l in 0..L-1:
    R = X
    U = RMSNorm(X)
    A = SelfAttention(U, positions)
    X = R + A

    R = X
    U = RMSNorm(X)
    M = SparseMoE(U)
    X = R + M

X = RMSNorm(X)
logits = X @ lm_head.weight^T
```

RMSNorm 中 `x` 是最后一维长度为 `H` 或 `D` 的向量，`eps` 是数值稳定项：

```text
RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight
```

RoPE 对每个 query/key head 的偶奇维做二维旋转。令一对维度为 `(x_1, x_2)`，位置角为 `theta_p`：

```text
rotate(x, p) = [x_1 * cos(theta_p) - x_2 * sin(theta_p),
                x_1 * sin(theta_p) + x_2 * cos(theta_p)]
```

Attention 使用 GQA。`A_q=32`，`A_kv=4`，每个 KV head 服务 `A_q / A_kv = 8` 个 Q heads：

```text
Q = X @ W_q^T
K = X @ W_k^T
V = X @ W_v^T

Q: [B, S, A_q, D]
K: [B, S, A_kv, D]
V: [B, S, A_kv, D]
```

对每个 query head `h_q`，映射到 KV head：

```text
h_kv = floor(h_q / (A_q / A_kv))
```

MoE expert 是 SwiGLU FFN。对 expert `e` 和 token 向量 `x_i: [H]`：

```text
gate_e = x_i @ W_gate_e^T
up_e   = x_i @ W_up_e^T
Expert_e(x_i) = W_down_e @ (silu(gate_e) * up_e)
```

按 PyTorch Linear 逻辑 shape 写为：

```text
W_gate_e: [I_moe, H]
W_up_e:   [I_moe, H]
W_down_e: [H, I_moe]
```

Qwen3 MoE 将 gate/up 融合存放：

```text
gate_up_proj[e]: [2 * I_moe, H]
chunk(gate_up_proj_output, 2) -> gate, up
```

MoE combine 对第 `i` 个 token：

```text
y_i = sum_{j=1..T} routing_weight_{i,j} * Expert_{expert_id_{i,j}}(x_i)
```

## 张量形状

所有 Linear weight shape 均为 PyTorch/Transformers 逻辑 shape `[out, in]`，计算为 `Y = X @ W^T`。

| 模块 | 输入 shape | 权重 shape | 输出 shape |
| --- | ---: | ---: | ---: |
| embedding | `[B, S]` | `[vocab_size, H]` | `[B, S, H]` |
| q_proj | `[B, S, H]` | `[A_q*D, H]` | `[B, S, A_q*D]` |
| k_proj | `[B, S, H]` | `[A_kv*D, H]` | `[B, S, A_kv*D]` |
| v_proj | `[B, S, H]` | `[A_kv*D, H]` | `[B, S, A_kv*D]` |
| o_proj | `[B, S, A_q*D]` | `[H, A_q*D]` | `[B, S, H]` |
| router | `[B*S, H]` | `[E, H]` | `[B*S, E]` |
| gate_up expert | `[N_e, H]` | `[2*I_moe, H]` | `[N_e, 2*I_moe]` |
| down expert | `[N_e, I_moe]` | `[H, I_moe]` | `[N_e, H]` |
| lm_head | `[B, S, H]` | `[vocab_size, H]` | `[B, S, vocab_size]` |

`N_e` 是 dispatch 后分配到 expert `e` 的 token 数，运行时动态变化。

## 与 Qwen3-30B-A3B 的对应关系

```text
hidden_states: [B, S, 2048]

q_proj weight: [4096, 2048]     # 4096 = 32 * 128
k_proj weight: [512, 2048]      # 512 = 4 * 128
v_proj weight: [512, 2048]
o_proj weight: [2048, 4096]

router weight: [128, 2048]

gate_up_proj: [128, 1536, 2048] # 1536 = 2 * 768
down_proj: [128, 2048, 768]
```

`intermediate_size=6144` 只描述 dense MLP。如果某层走 dense MLP，gate/up/down 使用 `I_dense=6144`；但 Qwen3-30B-A3B 默认 `mlp_only_layers=[]`、`decoder_sparse_step=1`，因此默认每层 FFN 都走 MoE，expert intermediate 是 `I_moe=768`。

```mermaid
flowchart TD
    X[hidden_states] --> LN1[input_layernorm]
    LN1 --> ATT[self_attn: Q/K/V + RoPE + GQA]
    ATT --> R1[residual add]
    R1 --> LN2[post_attention_layernorm]
    LN2 --> ROUTER[router: softmax + top-k]
    ROUTER --> EXPERTS[selected experts]
    EXPERTS --> COMBINE[weighted combine]
    COMBINE --> R2[residual add]
```

## 实现落点

> 实现落点：
> - 对应模块：`Qwen3MoeModel`、`Qwen3MoeDecoderLayer`、`Qwen3MoeSparseMoeBlock`、`Qwen3MoeTopKRouter`、`Qwen3MoeExperts`。
> - 对应张量：`q/k/v/o_proj`、`router.weight`、`gate_up_proj`、`down_proj`、`selected_experts`、`routing_weights`。
> - 对应 kernel：BF16 attention 先复用现有路径；MoE 先用 PyTorch reference，再替换为 dispatch/grouped GEMM/combine。
> - 验证方式：逐层对齐 Transformers Qwen3Moe BF16 输出，再比较 router top-k 和 MoE block 输出。

## 常见错误

- 把 `intermediate_size=6144` 用到 expert shape。
- 用 `[in, out]` 理解 PyTorch Linear weight。
- 用 `A_q=32` 计算 KV cache；KV cache 存 K/V heads，应使用 `A_kv=4`。
- 认为 top-k 后每个 expert 的 `N_e` 相同。
- 认为 active parameters 小就代表权重显存小。

## 最小验证方法

1. 构造小 batch：`B=1, S=4, H=2048`。
2. 用 Transformers Qwen3Moe 的 BF16 forward 作为 reference。
3. 在 nano-vLLM 侧实现相同 RMSNorm、attention、router、expert combine。
4. 检查：

```text
max_abs_error(hidden_states_layer_l)
topk_id_match_rate(router)
topk_order_match_rate(router)
max_abs_error(moe_output)
```

## 参考来源

集中见 [sources.md](./sources.md)：Qwen3 Technical Report、Qwen3 官方博客、Qwen3-30B-A3B HF config、Transformers Qwen3 MoE implementation。
