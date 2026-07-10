# 正确性、误差与性能验证

## 本文解决什么问题

本文定义实现 Qwen3 MoE 和 W4A16 量化后应该如何验证：单 Linear、QuantLinear、router、MoE block、端到端 logits、KV cache 压测分别看什么指标，如何区分普通连续误差和 top-k expert id 的离散结构变化。

## 前置知识

- Qwen3 MoE forward。
- W4A16 QuantLinear。
- Router top-k、dispatch、combine。
- 基本统计指标和 benchmark 指标。

## 核心结论

- 量化误差不能只看最终文本，需要从单算子到端到端分层验证。
- Router 验证必须包含 top-k id 一致率和 order 一致率。
- MoE block 验证必须按 expert 分解，再验证 combine 后输出。
- 性能验证要同时记录 tokens/s、prefill/decode latency、memory bandwidth、expert load imbalance 和 kernel launch count。

## 数学定义与公式

令 `Y_ref` 是 BF16/FP16 reference 输出，`Y_test` 是实现或量化输出。

Max absolute error：

```text
max_abs_error = max(abs(Y_ref - Y_test))
```

Mean absolute error：

```text
mean_abs_error = mean(abs(Y_ref - Y_test))
```

Relative error：

```text
relative_error = ||Y_ref - Y_test||_2 / (||Y_ref||_2 + eps)
```

Cosine similarity：

```text
cosine_similarity = dot(flatten(Y_ref), flatten(Y_test)) /
                    (||Y_ref||_2 * ||Y_test||_2 + eps)
```

SQNR：

```text
SQNR_dB = 20 * log10(||Y_ref||_2 / (||Y_ref - Y_test||_2 + eps))
```

Router top-k 指标：

```text
topk_set_match = set(ids_ref[i, :]) == set(ids_test[i, :])
topk_order_match = all(ids_ref[i, :] == ids_test[i, :])
```

Expert load distribution KL divergence：

```text
KL(P || Q) = sum_e P_e * log((P_e + eps) / (Q_e + eps))
```

其中 `P_e/Q_e` 是 reference/test 中 expert `e` 的 token 占比。

## 张量形状

| 验证对象 | Reference shape | Test shape | 核心指标 |
| --- | ---: | ---: | --- |
| Dense Linear | `[N, O]` | `[N, O]` | max/mean/relative/cos/SQNR |
| QuantLinear | `[N, O]` | `[N, O]` | 同上 |
| Router logits | `[B*S, E]` | `[B*S, E]` | logits error |
| Top-k ids | `[B*S, T]` | `[B*S, T]` | id/order match |
| Routing weights | `[B*S, T]` | `[B*S, T]` | mean/max error |
| Per-expert output | `[N_e, H]` | `[N_e, H]` | per-expert error |
| Combined MoE output | `[B*S, H]` | `[B*S, H]` | combined error |
| Layer hidden states | `[B, S, H]` | `[B, S, H]` | per-layer drift |
| Logits | `[B, S, vocab]` | `[B, S, vocab]` | logits drift/top token match |

## 与 Qwen3-30B-A3B 的对应关系

Qwen3-30B-A3B 验证重点：

- Router：`E=128`，`T=8`，top-k 离散变化会改变后续 expert 执行。
- Expert：`gate_up_proj: [128, 1536, 2048]`，`down_proj: [128, 2048, 768]`。
- GQA/KV cache：`A_kv=4`，KV cache 压测要用 KV heads 计算。
- Long context：BF16/FP16 KV cache 在 `B=1, S=128K` 时理论约 12 GiB，只是 KV tensor 本体。

## 实现落点

> 实现落点：
> - 对应模块：`QuantLinearW4A16`、`Qwen3MoeTopKRouter`、`Qwen3MoeExperts`、MoE dispatch/combine kernel、benchmark scripts。
> - 对应张量：Linear output、router logits/top-k、expert outputs、combined hidden states、KV cache bytes。
> - 对应 kernel：W4A16 GEMM、grouped GEMM、combine scatter-add、paged attention。
> - 验证方式：unit test、microbenchmark、end-to-end smoke test、KV peak memory test。

## 常见错误

- 只看生成文本，不看 logits 和 layer drift。
- Router 只看 logits error，不看 top-k id 是否改变。
- 只测均匀 routing，不测 skewed routing。
- 在 MoE combine 时忽略 token 原始顺序恢复。
- 使用随机输入验证通过后，直接认为真实 prompt 校准也可靠。
- 把 KV eviction/sparsification 的效果当成 KV quantization。

## 最小验证方法

### Dense FP16 Linear 与 Quantized Linear

```python
import torch
import torch.nn.functional as F

def fake_quant_per_group_int4(W, group_size):
    O, I = W.shape
    W_view = W.reshape(O, (I + group_size - 1) // group_size, group_size)
    max_abs = W_view.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = max_abs / 7.0
    W_q = torch.clamp(torch.round(W_view / scale), -8, 7)
    W_hat = (W_q * scale).reshape(O, I)
    return W_hat

torch.manual_seed(0)
N, I, O = 16, 2048, 1536
X = torch.randn(N, I, device="cuda", dtype=torch.float16)
W = torch.randn(O, I, device="cuda", dtype=torch.float16)

Y_ref = F.linear(X, W)
W_hat = fake_quant_per_group_int4(W.float(), group_size=128).to(torch.float16)
Y_q = F.linear(X, W_hat)

diff = (Y_ref - Y_q).float()
print("max_abs", diff.abs().max().item())
print("mean_abs", diff.abs().mean().item())
print("relative", diff.norm().item() / (Y_ref.float().norm().item() + 1e-6))
print("cosine", F.cosine_similarity(Y_ref.flatten().float(), Y_q.flatten().float(), dim=0).item())
```

这段伪代码显式 materialize `W_hat`，只用于数学正确性和误差直觉，不代表高性能 W4A16 kernel。

### Router 验证

```text
inputs: X_flat [B*S, H]
compute logits_ref/topk_ref with BF16 router
compute logits_test/topk_test with implementation under test

check:
- max_abs(logits)
- top-k set match rate
- top-k order match rate
- routing weight mean/max error
- expert token histogram
- KL divergence of load distribution
```

### MoE block 验证

```text
1. 固定 selected_experts/routing_weights，比较每个 expert 的 output。
2. 固定 expert output，比较 combine scatter/index_add。
3. 同时启用 router + experts + combine，比较 MoE block output。
4. 接入 decoder layer，比较 per-layer hidden drift。
```

### 端到端 smoke test

```text
model: Qwen3 MoE BF16 reference vs nano-vLLM implementation
prompt: short deterministic prompt
decode: greedy, fixed seed, max_new_tokens small

check:
- tokenizer input ids identical
- first forward logits max/mean error
- top-1 token match
- first N generated tokens match or drift reason recorded
- peak memory recorded
```

### 长上下文 / KV cache 压测

```text
context: 4K / 8K / 16K / 32K
batch: start from B=1, then increase
record:
- peak memory
- allocated KV blocks
- prefill latency
- decode latency
- tokens/s
- OOM threshold
```

## 参考来源

集中见 [sources.md](./sources.md)：Qwen3 config、Transformers Qwen3Moe、vLLM benchmark/quantization docs、PagedAttention、KIVI、KVQuant、GEAR。

## 常见误区检查

- 不要把 active parameters 误写成显存占用。
- 不要把 `intermediate_size=6144` 误写成 MoE expert intermediate。
- 不要用 Q heads 计算 KV cache，GQA 下应使用 KV heads。
- 不要把 W4A16 权重量化写成会自动减少 KV cache。
- 不要把 router top-k 误差当成普通连续数值误差；top-k id 变化是离散结构变化。
- 不要假设所有 expert token 数相同；实际 grouped GEMM shape 是动态且不均衡的。
- 不要把逻辑 weight shape 和 CUDA kernel 物理 layout 混为一谈。
