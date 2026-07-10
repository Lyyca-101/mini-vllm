# 均匀量化基础与 W4A16

## 本文解决什么问题

本文说明实现 Qwen3 MoE W4A16/INT4 weight-only quantization 之前必须掌握的基础数学、shape、metadata 内存账、误差来源和轻量验证方法。

本文重点回答四个问题：

- 量化实际在算什么：如何把浮点值映射到有限整数格点，再反量化回近似浮点值。
- 输入、输出、权重、scale、zero-point 和 packed INT4 的 shape 是什么。
- 量化误差来自 rounding、clipping、outlier、group size 和 metadata 约定的哪些环节。
- 后续如何在 nano-vLLM 的 `QuantLinearW4A16`、MoE expert 和 CUDA playground 中验证。

`02` 只覆盖基础量化数学、shape、内存账和基础验证。RTN 是最直接的基础量化方式；GPTQ、AWQ、SmoothQuant、SpQR 等属于更高级 PTQ 方法，它们的目标函数、校准策略和工程权衡放在 [03_llm_ptq_methods.md](./03_llm_ptq_methods.md)。

## 前置知识

- PyTorch / Transformers Linear 逻辑 shape：

```text
Linear weight: [out_features, in_features]
Y = X @ W^T
```

- `X` 表示 activation，`W` 表示 weight，`s` 表示 scale，`z` 表示 zero-point，`G` 表示 group size。
- `qmin/qmax` 表示量化整数范围，例如 signed INT4 是 `[-8, 7]`，unsigned INT4 是 `[0, 15]`。
- 本文中的 weight shape 是逻辑 shape；CUDA kernel 的物理 layout、packed INT4 layout、row-major/column-major 和 transposed load 可以不同。

## 核心结论

- 量化的核心是用有限整数格点近似浮点数；反量化后的 `x_hat` 只是原始 `x` 的近似。
- W4A16 是 weight-only quantization：权重是 4-bit，activation 通常仍是 FP16/BF16。
- W4A16 不等于 W4A4，也不等于 KV cache INT4；权重量化不会自动减少 activation、routing buffer、dispatch buffer 或 KV cache。
- INT4 两个值通常 packed 到一个 byte，但 signedness、zero-point、scale layout 和 padding 由具体格式与 kernel 决定。
- per-group quantization 通常沿 Linear 的 `in_features` 方向，也就是 GEMM 的 K 维分组。
- group size `G` 越小，动态范围越细，误差通常越小，但 scale/zero-point metadata 更多，kernel 访存和对齐更复杂。
- 高性能 W4A16 kernel 通常在 GEMM 内融合 unpack、dequant、multiply accumulate，不应先 materialize 完整 FP16 `W_hat` 大矩阵再 GEMM。

## 数学定义与公式

### 量化对象分类

量化对象可以是：

1. `weight quantization`：只量化权重，减少模型权重显存和权重带宽。
2. `activation quantization`：量化运行时 activation，减少 activation 带宽或启用低精度 GEMM。
3. `weight + activation quantization`：同时量化权重和 activation，例如 W8A8。
4. `KV cache quantization`：量化推理过程中缓存的 K/V，减少长上下文 KV cache 显存。

W4A16 是第一类的典型形式：

```text
W4A16:
  W: INT4 packed weight
  A: FP16/BF16 activation
```

它不是：

```text
W4A4:
  weight 和 activation 都是 4-bit

KV cache INT4:
  attention cache 中的 K/V 被量化到 4-bit
```

对 Qwen3-30B-A3B MoE 来说，W4A16 可以显著降低 expert 和 dense Linear 权重侧显存，但长上下文 OOM 仍可能由 KV cache 触发。

### 从浮点到整数格点

令 `x` 是待量化浮点值，`s` 是 scale，`z` 是 zero-point，`qmin/qmax` 是整数范围。Affine quantization：

```text
x_q = clamp(round(x / s) + z, qmin, qmax)
x_hat = s * (x_q - z)
```

其中：

- `x_q` 是逻辑整数值。
- `x_hat` 是反量化后的浮点近似。
- `round` 把浮点值映射到最近整数格点。
- `clamp` 把整数限制在 `[qmin, qmax]` 内。

如果用 min/max 估计 asymmetric affine quantization，常见写法是：

```text
num_quant_levels = qmax - qmin + 1
s = (x_max - x_min) / (qmax - qmin)
z = round(qmin - x_min / s)
```

这里 `num_quant_levels` 是可用整数格点数量。INT4 有 16 个格点，但这 16 个格点如何对应到 signed 或 unsigned 值取决于约定。

对称量化：

```text
s = max(abs(x)) / qmax
z = 0
x_q = clamp(round(x / s), qmin, qmax)
x_hat = s * x_q
```

对称量化通常省略 zero-point metadata，或者逻辑上认为 `z=0`。

### INT4 的取值范围

常见 INT4 逻辑范围：

```text
signed INT4:   qmin = -8, qmax = 7
unsigned INT4: qmin = 0,  qmax = 15
```

- symmetric quantization 通常更接近 signed INT4，zero-point 可取 0 或省略。
- affine/asymmetric quantization 通常需要 zero-point。
- 不同框架和 kernel 对 INT4 packing、zero-point 存储、signedness 的约定可能不同。
- 本文公式默认使用逻辑整数值；实际 kernel 中通常以 nibble 形式 packed 存储。

### round 的实现差异

数学公式中的 `round` 表示映射到最近整数格点，但实际实现可能不同：

- `round-to-nearest-even`：遇到 `.5` 时向偶数舍入。
- `round-half-away-from-zero`：遇到 `.5` 时远离 0。
- `stochastic rounding`：按概率随机舍入。
- CUDA、CPU、Python、PyTorch 可能使用不同硬件指令或库实现。

本文推导不依赖具体 tie-breaking 行为；但单元测试必须固定一种实现，或者显式模拟目标 kernel 的 rounding 行为。否则 small tensor 的 bit-level 对齐可能会失败。

### Weight-only dequant GEMM

对于 PyTorch Linear：

```text
X: [N, in]
W: [out, in]
Y: [N, out]
Y = X @ W^T
```

weight-only quantization 的逻辑计算是：

```text
Y = X @ dequant(W_q, s, z)^T
```

per-group 下，令 `g` 是 group id：

```text
W_hat[g, :] = s_g * (W_q[g, :] - z_g)
Y = X @ W_hat^T
```

这里 `W_hat` 是逻辑上的反量化权重。高性能实现通常不会显式生成完整 `W_hat`，而是在 GEMM kernel 内对 packed INT4 执行：

```text
load packed byte
unpack low/high nibble
convert nibble to logical INT4
load scale/zero-point
dequantize weight fragment
multiply FP16/BF16 activation
accumulate
```

### INT4 packing

两个 4-bit 值可以 packed 到一个 byte：

```text
low4  = q0 & 0x0F
high4 = (q1 & 0x0F) << 4
byte  = high4 | low4
```

unpack 时：

```text
q0 = byte & 0x0F
q1 = (byte >> 4) & 0x0F
```

如果逻辑值是 signed INT4，需要把 unsigned nibble 解释回 `[-8, 7]`，例如：

```text
if q >= 8:
    q_signed = q - 16
else:
    q_signed = q
```

> 易错点：
> - packed byte 中的 nibble 顺序可能是 low-first，也可能是 high-first。
> - 某些格式把 zero-point 也 packed 成 INT4，某些格式用 int8/int16/int32。
> - CUDA kernel 为了 tile 对齐可能要求 `in` 或 `out` padding 到特定倍数。

### PTQ、QAT、fake quantization、dynamic/static

这些术语描述的是量化流程，而不是某个单一 kernel：

```text
PTQ:
  训练完成后再量化，通常不重新训练模型。

QAT:
  训练或微调时模拟量化误差，让模型适应低精度。

fake quantization:
  forward 中执行 quantize + dequantize，数值上模拟低精度，
  但张量物理 dtype 仍可能是 FP32/FP16。

dynamic quantization:
  activation 的 scale/zero-point 在运行时根据当前输入动态计算。

static quantization:
  activation 的 scale/zero-point 通过校准数据预先确定，推理时固定使用。
```

W4A16 weight-only 不一定需要 activation static quantization；W8A8 通常更关心 activation calibration。fake quantization 是训练/仿真概念，不等于真实 INT4/INT8 kernel。

### 校准是什么

校准用于确定 scale、zero-point、clipping range 或 activation statistics。

- 校准不是训练。
- 校准通常不更新模型权重。
- 校准数据需要尽量代表推理输入分布。
- min/max calibration 最简单，但容易受 outlier 影响。
- percentile calibration 会主动忽略极端值。
- MSE/KL histogram calibration 会搜索 clipping range，使量化前后分布差异较小。
- 对 weight-only W4A16，基础 RTN 的权重 scale 可以直接从权重张量统计得到。
- GPTQ/AWQ 这类高级 PTQ 方法仍可能需要 calibration data 来估计 activation 分布或误差敏感性；细节见 [03_llm_ptq_methods.md](./03_llm_ptq_methods.md)。
- MoE 模型还要注意 expert 覆盖不均；细节见 [04_quantized_moe_math.md](./04_quantized_moe_math.md)。

### 误差来源

量化误差至少包含两类：

```text
granular error:
  输入值落在 clipping range 内，但被映射到有限整数格点导致的 rounding error。

clipping / overload error:
  输入值超过 clipping range，被 clamp 到 qmin/qmax 导致的大误差。
```

outlier 会带来取舍：

- 如果用 min/max 覆盖 outlier，`s` 会变大，普通值的量化分辨率下降，granular error 增大。
- 如果缩小 clipping range 保护主体分布，outlier 会被截断，overload error 增大。
- percentile、MSE、KL calibration 本质上是在“保护 outlier”和“提高主体分布分辨率”之间做取舍。

## 张量形状

### 基础 Linear shape

所有 Linear weight shape 使用 PyTorch / Transformers 约定：

```text
X: [N, in]
W: [out, in]
Y: [N, out]
Y = X @ W^T
```

### 量化粒度与 scale shape

对 Linear weight：

```text
W: [out, in]
Y = X @ W^T
```

常见量化粒度：

```text
per-tensor:
  一个 scale/zero-point 覆盖整个 W。
  scale shape: []

per-channel:
  每个 output row 一个 scale/zero-point。
  scale shape: [out]

per-group:
  每个 output row 沿 in_features 方向切成多个 group。
  scale shape: [out, ceil(in / G)]
```

对 GEMM 来说，`in_features` 通常对应 K 维。per-group quantization 通常沿 K 维分组。group size 越小，动态范围越细，误差通常越小，但 metadata 和 kernel 复杂度越高；group size 过大时，一个 outlier 会拉大整个 group 的 scale，导致普通值分辨率下降。

### Per-group W4A16 shape 表

令 `O=out_features`，`I=in_features`：

| 张量 | Shape | 说明 |
| --- | ---: | --- |
| `W` | `[O, I]` | 原始 FP16/BF16 weight |
| `W_q` | `[O, I]` 的 INT4 逻辑矩阵 | 数学公式使用的逻辑整数 |
| `W_packed` | `[O, ceil(I / 2)]` bytes | 两个 INT4 一个 byte 的简单逻辑布局 |
| `scale` | `[O, ceil(I / G)]` | per-output-row、per-group scale |
| `zero_point` | `[O, ceil(I / G)]` | asymmetric quantization 常用 |
| `X` | `[N, I]` | FP16/BF16 activation |
| `Y` | `[N, O]` | FP16/BF16 output |

> 小贴士：
> - 这是逻辑布局示例，不是某个 kernel 的唯一物理 layout。
> - packed layout 可能按 tile、group、expert 或 column-interleaved 组织。
> - 逻辑 shape 和 CUDA 物理存储 layout 必须在 weight loader 与 kernel contract 中分别说明。

### Metadata 内存账

per-group INT4 weight-only 的理论内存账：

```text
group_count_per_row = ceil(in / G)

INT4_weight_bytes = out * ceil(in / 2)

scale_count = out * group_count_per_row
scale_bytes = scale_count * bytes_per_scale

zero_point_count = out * group_count_per_row
zero_point_bytes = zero_point_count * bytes_per_zero_point

total_quantized_bytes
  = INT4_weight_bytes + scale_bytes + zero_point_bytes + padding_bytes
```

说明：

- symmetric quantization 可以没有 zero-point metadata，或者逻辑上 `z=0`。
- asymmetric quantization 通常需要存储 zero-point。
- zero-point 可能用 int8、int16、int32 或 packed int4 存储，具体取决于实现。
- CUDA kernel 可能为了 tile 对齐、vectorized load、group size 对齐而引入 padding。
- 上式区分“理论最小值”和“实际 kernel layout”；真实显存还会包含 allocator、tensor header、alignment 和 framework metadata。

## 与 Qwen3-30B-A3B 的对应关系

### 关键 Linear shape

Qwen3-30B-A3B 默认 `H=2048`，`A_q=32`，`A_kv=4`，`D=128`，`E=128`，`I_moe=768`。注意所有 Linear weight 都是 `[out, in]`：

| 模块 | 逻辑 shape | Qwen3-30B-A3B 实例 | 说明 |
| --- | ---: | ---: | --- |
| `hidden_states` | `[B, S, H]` | `[B, S, 2048]` | activation |
| `q_proj.weight` | `[A_q * D, H]` | `[4096, 2048]` | `4096 = 32 * 128` |
| `k_proj.weight` | `[A_kv * D, H]` | `[512, 2048]` | `512 = 4 * 128` |
| `v_proj.weight` | `[A_kv * D, H]` | `[512, 2048]` | KV heads |
| `o_proj.weight` | `[H, A_q * D]` | `[2048, 4096]` | attention output |
| `router.weight` | `[E, H]` | `[128, 2048]` | 通常先保留 BF16/FP16 |
| `gate_up_proj` | `[E, 2 * I_moe, H]` | `[128, 1536, 2048]` | `1536 = 2 * 768` |
| `down_proj` | `[E, H, I_moe]` | `[128, 2048, 768]` | expert down projection |

`intermediate_size=6144` 是 dense MLP intermediate size；`moe_intermediate_size=768` 是每个 MoE expert 的 intermediate size。Qwen3-30B-A3B 中 `mlp_only_layers=[]` 且 `decoder_sparse_step=1`，默认每层 FFN 都走 MoE block，不要把 `6144` 用于 expert `gate_proj/up_proj/down_proj` shape。

### 单 expert metadata 例子

假设 `G=128`，只看单个 expert 的理论 INT4 payload 和 FP16 scale，不包含 zero-point 与 padding。

`gate_up_proj[e]`：

```text
gate_up_proj[e]: [1536, 2048]
G = 128

group_count_per_row = 2048 / 128 = 16
scale_count = 1536 * 16 = 24576
INT4_weight_bytes = 1536 * ceil(2048 / 2) = 1572864 bytes
```

如果 `scale` 用 FP16：

```text
scale_bytes = 24576 * 2 = 49152 bytes
```

`down_proj[e]`：

```text
down_proj[e]: [2048, 768]
G = 128

group_count_per_row = 768 / 128 = 6
scale_count = 2048 * 6 = 12288
INT4_weight_bytes = 2048 * ceil(768 / 2) = 786432 bytes
```

如果 `scale` 用 FP16：

```text
scale_bytes = 12288 * 2 = 24576 bytes
```

只统计 expert weight INT4 payload：

```text
per_expert_INT4_payload = 1572864 + 786432 = 2359296 bytes ~= 2.25 MiB
all_experts_INT4_payload = 2359296 * 128 = 301989888 bytes ~= 288 MiB
```

这只是 expert 权重 payload 的理论值，不包含 router、attention、embedding、lm_head、scale、zero-point、padding、allocator overhead、KV cache，也不代表真实 serving 显存。

### active params 与权重显存

MoE 每个 token 只路由到 top-`T=8` 个 experts，但 serving 通常仍需加载全部 expert 权重，除非实现 expert offload、sharding 或 caching。因此 active parameters 小不等于权重显存小。W4A16 降低的是权重侧显存和带宽，不会自动降低 KV cache。

## 实现落点

> 实现落点：
> - 对应模块：`QuantLinearW4A16`、`QuantMoeExpertsW4A16`、weight loader、量化 playground。
> - 对应张量：`W_packed`、`scale`、`zero_point`、FP16/BF16 `X`、FP16/BF16 `Y`。
> - 对应 kernel：W4A16 dequant GEMM；后续可扩展到 grouped GEMM expert kernel。
> - 验证方式：quant-dequant 数值误差、metadata shape/bytes 计数、`Y_ref` 与 `Y_quant` 误差。

实现时建议先做三层 contract：

1. 逻辑数学 contract：`W_q: [out, in]`，`scale: [out, ceil(in/G)]`，`Y = X @ W_hat^T`。
2. 文件格式 contract：checkpoint 中 packed weight、scale、zero-point 的命名、dtype 和 shape。
3. kernel layout contract：物理 packing 顺序、tile 对齐、vectorized load、group 与 K 维映射关系。

## 常见错误

- 把 W4A16 写成 activation 也被量化；W4A16 中 activation 通常仍是 FP16/BF16。
- 把 W4A16 等同于 KV cache INT4；两者作用对象完全不同。
- 忽略 zero-point metadata；asymmetric quantization 通常需要存储 `z`。
- 只统计 INT4 payload，不统计 scale、zero-point、padding 和 allocator overhead。
- 把 logical shape `[out, in]` 和 CUDA physical layout 混为一谈。
- 默认 Python/PyTorch/CUDA 的 rounding 行为完全一致。
- 用过大的 group size，让单个 outlier 拉大整个 group 的 scale。
- 在高性能路径中先 materialize 完整 FP16 `W_hat`，丢掉 W4A16 的显存和带宽收益。

## 最小验证方法

### 1. 量化-反量化数值验证

构造小 tensor，固定 rounding 行为，比较 `x` 与 `x_hat`：

```python
import torch

x = torch.tensor([-1.3, -0.2, 0.0, 0.4, 1.7], dtype=torch.float32)
qmin, qmax = -8, 7
s = x.abs().max() / qmax
z = 0

x_q = torch.clamp(torch.round(x / s), qmin, qmax)
x_hat = s * x_q

max_abs_error = (x - x_hat).abs().max()
mean_abs_error = (x - x_hat).abs().mean()
```

### 2. Metadata 计数验证

给定 `out, in, G`，检查 group、scale、zero-point 和 INT4 payload：

```python
import math

def int4_metadata(out, in_features, G, bytes_per_scale=2, bytes_per_zero_point=0, padding_bytes=0):
    group_count_per_row = math.ceil(in_features / G)
    int4_weight_bytes = out * math.ceil(in_features / 2)
    scale_count = out * group_count_per_row
    scale_bytes = scale_count * bytes_per_scale
    zero_point_count = out * group_count_per_row
    zero_point_bytes = zero_point_count * bytes_per_zero_point
    total_quantized_bytes = int4_weight_bytes + scale_bytes + zero_point_bytes + padding_bytes
    return {
        "group_count_per_row": group_count_per_row,
        "INT4_weight_bytes": int4_weight_bytes,
        "scale_count": scale_count,
        "scale_bytes": scale_bytes,
        "zero_point_count": zero_point_count,
        "zero_point_bytes": zero_point_bytes,
        "total_quantized_bytes": total_quantized_bytes,
    }

gate_up = int4_metadata(out=1536, in_features=2048, G=128)
down = int4_metadata(out=2048, in_features=768, G=128)
```

预期 sanity check：

```text
gate_up_proj[e]:
  scale_count = 24576
  INT4_weight_bytes = 1572864

down_proj[e]:
  scale_count = 12288
  INT4_weight_bytes = 786432
```

### 3. W4A16 Linear 形状验证

不需要真实模型权重，只验证 shape contract：

```text
X:      [M, in]
W_q:    [out, in] logical INT4
scales: [out, ceil(in / G)]
Y:      [M, out]
```

伪代码：

```python
M, in_features, out, G = 4, 2048, 1536, 128
X = torch.randn(M, in_features, dtype=torch.float16)
W_q = torch.randint(-8, 8, (out, in_features), dtype=torch.int8)
scales = torch.rand(out, (in_features + G - 1) // G, dtype=torch.float16)

# naive reference: 只用于验证数学，不代表高性能实现
W_hat = torch.empty(out, in_features, dtype=torch.float16)
for row in range(out):
    for g in range((in_features + G - 1) // G):
        beg = g * G
        end = min((g + 1) * G, in_features)
        W_hat[row, beg:end] = W_q[row, beg:end].to(torch.float16) * scales[row, g]

Y = X @ W_hat.T
assert Y.shape == (M, out)
```

## 参考来源

集中见 [sources.md](./sources.md)：Practical Quantization in PyTorch、Hugging Face Quantization overview/concepts、bitsandbytes docs、Visual Guide to Quantization、Quantization for Neural Networks，以及后续 PTQ 方法和工程文档。
