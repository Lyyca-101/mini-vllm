# Kernel 数学、Shape 与 KV Cache 估算

## 本文解决什么问题

本文把 Qwen3-30B-A3B MoE 量化落到 kernel 视角：dense/quantized Linear 怎么组织，QKV/GQA/KV cache shape 怎么算，MoE dispatch buffer 和 grouped GEMM 的动态 shape 是什么，INT4 packed weight 和 scale layout 如何影响 kernel，以及长上下文 KV cache 压力如何估算。

## 前置知识

- PyTorch Linear 逻辑 shape：`W: [out, in]`，`Y = X @ W^T`。
- CUDA kernel 中逻辑 shape 和物理 layout 可能不同。
- W4A16 表示 activation 为 BF16/FP16，weight 为 packed INT4。
- MoE routing 后每个 expert 的 token 数 `N_e` 动态变化。

## 核心结论

- 文档中的 Linear weight shape 都是逻辑 shape `[out, in]`；packed INT4 layout 是物理存储，不应混淆。
- Qwen3-30B-A3B 的 MoE expert 使用 `I_moe=768`，不是 dense `intermediate_size=6144`。
- W4A16 权重量化降低权重侧显存和带宽；KV cache 仍按 KV dtype 计算。
- GQA 的 KV cache 使用 `A_kv=4`，不是 `A_q=32`。
- MoE kernel 主要瓶颈常见于 dispatch scatter、小 batch expert GEMM、dequant bandwidth、combine scatter-add、load imbalance 和 kernel launch overhead。

## 数学定义与公式

Dense Linear：

```text
X: [N, I]
W: [O, I]          # PyTorch / Transformers logical shape
Y = X @ W^T
Y: [N, O]
```

W4A16 QuantLinear：

```text
W_hat[g, :] = s_g * (W_q[g, :] - z_g)
Y = X @ W_hat^T
```

其中：

- `W_q` 是逻辑 INT4 weight，物理上 packed。
- `s_g/z_g` 是 group `g` 的 scale/zero-point。
- `W_hat` 是逻辑反量化结果，高性能 kernel 不应显式 materialize。

MoE grouped GEMM 的抽象：

```text
for expert e in 0..E-1:
    X_e: [N_e, H]
    gate_up_e = X_e @ gate_up_proj[e]^T
    hidden_e = silu(gate_e) * up_e
    Y_e = hidden_e @ down_proj[e]^T
```

Combine：

```text
Y[token_i] += routing_weight[i, slot] * Y_e[row_for_token_i]
```

## 张量形状

### Qwen3-30B-A3B 关键逻辑 shape

| 模块 | 数学 shape | Qwen3-30B-A3B 实例 | 说明 |
| --- | ---: | ---: | --- |
| hidden_states | `[B, S, H]` | `[B, S, 2048]` | block 输入输出 |
| q_proj weight | `[A_q*D, H]` | `[4096, 2048]` | `4096 = 32 * 128` |
| k_proj weight | `[A_kv*D, H]` | `[512, 2048]` | `512 = 4 * 128` |
| v_proj weight | `[A_kv*D, H]` | `[512, 2048]` | `512 = 4 * 128` |
| o_proj weight | `[H, A_q*D]` | `[2048, 4096]` | attention output projection |
| router weight | `[E, H]` | `[128, 2048]` | router logits |
| gate_up_proj | `[E, 2*I_moe, H]` | `[128, 1536, 2048]` | `1536 = 2 * 768` |
| down_proj | `[E, H, I_moe]` | `[128, 2048, 768]` | expert down |

`intermediate_size=6144` 是 dense MLP intermediate size。Qwen3-30B-A3B config 中 `mlp_only_layers=[]` 且 `decoder_sparse_step=1`，默认每层 FFN 都走 MoE block，因此 expert shape 使用 `I_moe=768`。

### QKV projection shape

Prefill 逻辑：

```text
X: [B*S, H]
Q = X @ W_q^T -> [B*S, A_q*D]  -> view [B, S, A_q, D]
K = X @ W_k^T -> [B*S, A_kv*D] -> view [B, S, A_kv, D]
V = X @ W_v^T -> [B*S, A_kv*D] -> view [B, S, A_kv, D]
```

Decode 单 token 常见逻辑：

```text
X: [num_tokens, H]
Q: [num_tokens, A_q, D]
K: [num_tokens, A_kv, D]
V: [num_tokens, A_kv, D]
```

GQA 中 K/V 不按 Q heads 存储；attention kernel 中把一个 KV head broadcast/repeat 给多个 Q heads。

### MoE dispatch buffer shape

Router 输出：

```text
selected_experts: [B*S, T]
routing_weights: [B*S, T]
```

展开 token-expert pair：

```text
pair_count = B * S * T
expert_ids_flat: [pair_count]
token_ids_flat: [pair_count]
slot_ids_flat: [pair_count]
```

按 expert 排序或分桶后：

```text
expert_offsets: [E + 1]
dispatch_x: [pair_count, H]       # 简单实现会复制 token
dispatch_weight: [pair_count]     # routing alpha
```

对 expert `e`：

```text
start = expert_offsets[e]
end = expert_offsets[e + 1]
N_e = end - start
X_e = dispatch_x[start:end]       # [N_e, H]
```

> 易错点：
> - `sum_e N_e = B * S * T`，不是 `B * S`。
> - 同一个 token 可能出现在 8 个 expert bucket 中。
> - `N_e` 不均衡，grouped GEMM 的 batch shape 是动态的。

### Quantized Linear packed layout

逻辑 shape：

```text
W: [O, I]
W_q logical: [O, I] int4
```

一种简单 packed layout：

```text
W_packed: [O, ceil(I / 2)] uint8
```

每个 byte 放两个 INT4：

```text
byte = (q1 & 0x0F) << 4 | (q0 & 0x0F)
```

Scale layout 示例：

```text
scale: [O, ceil(I / G)]
zero_point: [O, ceil(I / G)]
```

对 MoE expert，增加 expert 维：

```text
gate_up_packed: [E, 2*I_moe, ceil(H / 2)]
gate_up_scale:  [E, 2*I_moe, ceil(H / G)]

down_packed: [E, H, ceil(I_moe / 2)]
down_scale:  [E, H, ceil(I_moe / G)]
```

这是逻辑友好的布局示例。实际 kernel 可能改成 tile-major、interleaved 或 backend-specific layout，以换取 coalesced load 和 tensor core 友好访问。

## 与 Qwen3-30B-A3B 的对应关系

### KV cache 通用公式

```text
KV_elements = B * S * L * 2 * A_kv * D
KV_bytes = B * S * L * 2 * A_kv * D * bytes_per_element
```

代入 Qwen3-30B-A3B：

```text
per_token_per_layer = 2 * 4 * 128 = 1024 elements
per_token_all_layers_bf16 = 1024 * 48 * 2 bytes = 98304 bytes ~= 96 KiB/token
```

> 小贴士：
> - `2` 表示 K 和 V。
> - GQA 下使用 `A_kv=4`，不是 `A_q=32`。
> - batch size 翻倍，KV cache 显存近似线性翻倍。
> - 多并发 serving 下，KV cache 压力取决于所有 active sequences 的 token 总数，而不只是单请求上下文长度。
> - W4A16 只降低权重侧，不降低 KV cache，除非额外实现 KV cache quantization。

Assumption: batch size `B = 1`，下表只估算 KV cache tensor 本体，不含 block table、allocator fragmentation、workspace、activation temporary buffer、权重和 runtime overhead。

| Context `S` | BF16/FP16 KV | FP8/INT8 KV | INT4 KV |
| ---: | ---: | ---: | ---: |
| 4K | 0.375 GiB | 0.1875 GiB | 0.09375 GiB |
| 8K | 0.75 GiB | 0.375 GiB | 0.1875 GiB |
| 16K | 1.5 GiB | 0.75 GiB | 0.375 GiB |
| 32K | 3.0 GiB | 1.5 GiB | 0.75 GiB |
| 128K | 12.0 GiB | 6.0 GiB | 3.0 GiB |
| 262K | 24.0 GiB | 12.0 GiB | 6.0 GiB |

`262K` 按 `262144` tokens 估算。真实框架是否支持 FP8/INT8/INT4 KV cache 取决于版本、模型和 attention kernel，不能从 W4A16 权重量化自动推出。

## 实现落点

> 实现落点：
> - 对应模块：`QuantLinearW4A16`、`QuantMoeExpertsW4A16`、MoE dispatch/combine playground、KV cache benchmark。
> - 对应张量：packed INT4 weights、scale/zero-point、dispatch buffers、expert offsets、KV cache blocks。
> - 对应 kernel：dequant GEMM、grouped GEMM、scatter dispatch、scatter/index_add combine、paged attention。
> - 验证方式：microbenchmark 覆盖 prefill/decode shape、expert load histogram、KV peak memory、kernel launch count。

## 常见错误

- 把 logical shape `[out, in]` 和 packed physical layout 混为一谈。
- 先 materialize `W_hat` 再 GEMM，然后用该结果评估 W4A16 性能。
- 用 `intermediate_size=6144` 计算 expert gate/up/down shape。
- 用 `A_q=32` 计算 KV cache。
- 只看 active params，不估算全部 expert 权重和 KV cache。
- 忽略 `B*S*T` dispatch expansion 带来的 temporary buffer。

## 最小验证方法

1. Shape unit test：

```text
assert q_weight.shape == [4096, 2048]
assert k_weight.shape == [512, 2048]
assert gate_up.shape == [128, 1536, 2048]
assert down.shape == [128, 2048, 768]
```

2. Dispatch/combine invariant：

```text
pair_count == B * S * T
sum(expert_token_counts) == pair_count
combined_output.shape == [B*S, H]
```

3. KV cache estimator：

```text
expected_bytes = B * S * L * 2 * A_kv * D * bytes_per_element
```

4. Microbenchmark 起点：

- `B*S = 1, 8, 32, 128, 512`
- routing 分布：uniform、single-hot skew、Zipf-like skew
- group size：`G=32, 64, 128`
- dtype：BF16 baseline、W4A16 test

## 参考来源

集中见 [sources.md](./sources.md)：Qwen3 HF config、Transformers Qwen3Moe implementation、vLLM quantization docs、PagedAttention、KIVI、KVQuant、GEAR、W4A16 fused kernel 资料。

## 数据流图

```mermaid
flowchart LR
    X[FP16/BF16 X] --> PACKED[Load packed INT4 W]
    PACKED --> UNPACK[unpack nibbles]
    SCALE[load scale/zp] --> DEQ[dequant in registers]
    UNPACK --> DEQ
    DEQ --> MMA[multiply accumulate]
    X --> MMA
    MMA --> Y[FP16/BF16 Y]
```

```mermaid
flowchart TD
    TOK[X_flat tokens] --> ROUTE[top-k router]
    ROUTE --> PAIRS[token-expert pairs]
    PAIRS --> SORT[sort/bucket by expert]
    SORT --> GMM[grouped GEMM per expert]
    GMM --> COMBINE[scatter/index_add combine]
    COMBINE --> OUT[Y_flat]
```

## Roofline 直觉

W4A16 GEMM 的性能取决于 arithmetic intensity：

```text
arithmetic_intensity = FLOPs / bytes_loaded
```

Decode 阶段 `N` 很小，activation 复用少，weight load/dequant 成本占比高，容易 memory-bound 或 launch-bound。Prefill 阶段 `N` 较大，weight 复用增加，更可能接近 compute-bound。MoE 中每个 expert 的 `N_e` 可能很小，即使总 token 数大，也会因为 load imbalance 退化成许多小 GEMM。
