# MoE 专属量化数学

## 本文解决什么问题

本文说明 Qwen3 MoE 量化为什么比 dense MLP 更麻烦：router top-k 是离散结构变化，expert activation 分布不一致，dispatch 后 grouped GEMM shape 动态不均衡。本文给出 routing、expert quantization、dispatch/combine 的公式、shape 和验证指标。

## 前置知识

- Qwen3 MoE forward。
- W4A16/INT4 weight-only quantization。
- top-k routing 和 scatter/index_add。

## 核心结论

- Router 通常不优先量化：参数小、计算少，但 top-k id 对 logits 小扰动敏感。
- MoE expert 应优先考虑 expert-wise 或 group-wise quantization，避免所有 experts 共享粗糙 scale。
- 校准集必须观察 expert 覆盖率，否则低频 expert 容易被量化坏。
- 验证不能只看 final output error，必须看 top-k expert id 一致率、top-k order 一致率和 expert load distribution。

## 数学定义与公式

令 `X: [B, S, H]` 是进入 MoE block 前的 activation。展平成：

```text
X_flat: [B*S, H]
```

Router 权重：

```text
W_router: [E, H] = [128, 2048]
```

Router 计算：

```text
router_logits = X_flat @ W_router^T
router_logits: [B*S, E]

router_probs = softmax(router_logits)

routing_weights, selected_experts = topk(router_probs, k=T)
routing_weights: [B*S, T]
selected_experts: [B*S, T]

if norm_topk_prob:
    routing_weights = routing_weights / sum(routing_weights, dim=-1, keepdim=True)
```

对 token `i` 和 top-k slot `j`：

```text
e = selected_experts[i, j]
alpha = routing_weights[i, j]
y_i += alpha * Expert_e(x_i)
```

Expert 计算：

```text
gate, up = linear(x_i, gate_up_proj[e]).chunk(2)
h = silu(gate) * up
out = linear(h, down_proj[e])
```

W4A16 expert weight 的逻辑反量化：

```text
W_hat_e[g, :] = s_{e,g} * (W_q_{e,g} - z_{e,g})
Y_e = X_e @ W_hat_e^T
```

这里 `e` 是 expert id，`g` 是 group id。高性能实现中 `W_hat_e` 不 materialize。

## 张量形状

| 张量 | Shape | 说明 |
| --- | ---: | --- |
| `X` | `[B, S, H]` | MoE block 输入 |
| `X_flat` | `[B*S, H]` | router 输入 |
| `W_router` | `[E, H]` | router linear weight |
| `router_logits` | `[B*S, E]` | 每 token 对每 expert 的 logit |
| `router_probs` | `[B*S, E]` | softmax 概率 |
| `selected_experts` | `[B*S, T]` | top-k expert ids |
| `routing_weights` | `[B*S, T]` | top-k expert weights |
| `tokens_by_expert[e]` | dynamic list | 分配给 expert `e` 的 token ids |
| `X_e` | `[N_e, H]` | dispatch 后 expert `e` 的输入 |
| `gate_up_proj` | `[E, 2*I_moe, H]` | fused gate/up |
| `down_proj` | `[E, H, I_moe]` | expert down |
| `Y_e` | `[N_e, H]` | expert `e` 输出 |
| `Y_flat` | `[B*S, H]` | combine 后输出 |

Dispatch 抽象：

```text
tokens_by_expert[e] = { token i | e in selected_experts[i, :] }
```

Combine 抽象：

```text
output[token_i] += routing_weight[i, slot] * expert_output
```

## 与 Qwen3-30B-A3B 的对应关系

```text
H = 2048
E = 128
T = 8
I_moe = 768

router weight: [128, 2048]
gate_up_proj: [128, 1536, 2048]
down_proj: [128, 2048, 768]
```

`1536 = 2 * 768`，因为 gate projection 和 up projection 融合存放。不要把 dense `intermediate_size=6144` 用到 MoE expert。

MoE 量化比 dense MLP 更麻烦：

1. Expert 使用频率不均，低频 expert 校准样本少。
2. 每个 expert 的 activation 分布不同，共享 scale 容易偏向高频 expert。
3. Router top-k 对小扰动敏感，id 变化是离散跳变。
4. Grouped GEMM shape 动态变化，每个 expert 的 `N_e` 不同。
5. W4A16 权重量化不减少 KV cache。
6. active params 小不等于权重显存小，serving 通常仍需加载全部 experts。

## 实现落点

> 实现落点：
> - 对应模块：`Qwen3MoeTopKRouter`、`Qwen3MoeExperts`、`Qwen3MoeSparseMoeBlock`、`QuantMoeExpertsW4A16`。
> - 对应张量：`router_logits`、`selected_experts`、`routing_weights`、`tokens_by_expert`、packed expert weights。
> - 对应 kernel：dispatch scatter、expert grouped GEMM、combine scatter/index_add。
> - 验证方式：router top-k 一致率、expert token histogram、per-expert output error、combined output error。

## 常见错误

- 量化 router 后只看 final hidden error，不检查 top-k ids。
- 把 top-k id 变化当作普通浮点误差；它会改变执行的 expert。
- 所有 experts 共享一套 scale，导致低频 expert 误差不可控。
- 认为每个 expert 的 token 数接近均匀。
- combine 使用低精度 accumulation 导致 top-k 多 expert 求和误差放大。建议 combine accumulation 至少用 FP32 或 BF16/FP16 中经过验证的路径。

## 最小验证方法

Router 验证：

```text
logits_error = max_abs(logits_ref - logits_test)
topk_id_match_rate = mean(set(ids_ref) == set(ids_test))
topk_order_match_rate = mean(ids_ref == ids_test)
routing_weight_error = mean_abs(weights_ref - weights_test)
load_kl = KL(hist_ref || hist_test)
```

MoE block 验证：

```text
for each expert e:
    compare Expert_e_ref(X_e) vs Expert_e_quant(X_e)

compare combined_output_ref vs combined_output_quant
compare per-layer hidden_states drift
```

最小伪代码：

```python
X_flat = hidden_states.reshape(B * S, H)
logits = X_flat @ router_weight.T
probs = softmax(logits, dim=-1)
weights, ids = topk(probs, k=T)
weights = weights / weights.sum(dim=-1, keepdim=True)

out = zeros_like(X_flat)
for i in range(B * S):
    for slot in range(T):
        e = ids[i, slot]
        alpha = weights[i, slot]
        out[i] += alpha * expert_forward(e, X_flat[i])
```

## 参考来源

集中见 [sources.md](./sources.md)：Transformers Qwen3Moe implementation、Sparsely-Gated MoE、Switch Transformer、MoEQuant、DeepSeekMoE、OLMoE。
