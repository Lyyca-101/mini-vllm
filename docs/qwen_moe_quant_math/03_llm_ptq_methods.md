# LLM 后训练量化方法图谱

## 本文解决什么问题

本文整理实现 Qwen3 MoE W4A16 前需要理解的 LLM PTQ 方法：它们实际优化什么目标、需要什么校准数据、影响哪些张量、推理时对应什么 kernel，以及是否适合作为 Qwen3-30B-A3B MoE 的第一阶段方案。

## 前置知识

- 均匀量化、scale、zero-point、group size。
- Linear 逻辑 shape：`W: [out, in]`，`Y = X @ W^T`。
- Transformer block 中 attention projection、MLP/expert projection 的作用。

## 核心结论

- GPTQ/AWQ/SmoothQuant 等是量化算法，不是单一文件格式。
- compressed-tensors、GPTQModel、AWQ checkpoint、GGUF 等是权重承载或生态格式，不等于数学算法本身。
- W4A16 对 nano-vLLM 的第一阶段最现实：activation 仍是 BF16/FP16，主要改 weight loader、QuantLinear、MoE expert GEMM。
- W8A8/FP8 需要 activation quantization 和硬件/框架支持，kernel 与校准复杂度更高。

## 数学定义与公式

统一目标可以写成“让量化层输出接近原始层输出”。令 `X` 是校准 activation，`W` 是原权重，`W_q` 是量化后再反量化的有效权重：

```text
min || X @ W^T - X @ W_q^T ||_2^2
```

等价写法也常见为：

```text
min || W X_calib - W_q X_calib ||_2^2
```

具体取决于把 token 维放在左边还是右边。本文档实现视角采用 PyTorch Linear：

```text
Y = X @ W^T
W: [out, in]
X: [N, in]
Y: [N, out]
```

## 张量形状

| 对象 | Shape | 用途 |
| --- | ---: | --- |
| `X_calib` | `[N, in]` | 校准 activation |
| `W` | `[out, in]` | 原始权重 |
| `W_q` | `[out, in]` logical INT4/INT8 | 量化权重 |
| `scale` | `[out, ceil(in/G)]` 或变体 | per-group/per-channel scale |
| `Y_ref` | `[N, out]` | 原始层输出 |
| `Y_q` | `[N, out]` | 量化层输出 |

## 与 Qwen3-30B-A3B 的对应关系

量化方法需要分别评估 attention projections、MoE expert projections 和 router：

- `q/k/v/o_proj`：影响 attention logits、KV cache 内容和输出。
- `gate_up_proj/down_proj`：权重规模最大，是 W4A16 的主要收益来源。
- `router.weight`：参数小但 top-k 离散敏感，通常先保留 BF16/FP16。
- `lm_head`：可能很大，但对输出 logits 直接敏感，需单独验证。

## 实现落点

> 实现落点：
> - 对应模块：weight loader、`QuantLinearW4A16`、`QuantMoeExpertsW4A16`。
> - 对应张量：packed weight、scale、zero-point、校准 activation。
> - 对应 kernel：W4A16 dequant GEMM；W8A8/FP8 需要 activation quant/dequant 或原生低精度 GEMM。
> - 验证方式：层输出误差、per-layer drift、端到端 logits drift、router top-k 一致率。

## 常见错误

- 把算法和 checkpoint 格式混为一谈。
- 用 dense 模型的经验直接推断 MoE expert 量化误差。
- 忽略校准集对各 expert 覆盖不均。
- 把 FP8 当作 INT8；FP8 是浮点格式，依赖硬件和 kernel 支持。
- 认为 W4A16 会加速所有场景；小 batch、动态 MoE、launch overhead 可能抵消收益。

## 最小验证方法

1. 对每类 Linear 抽取校准 activation `X_calib`。
2. 用同一量化算法生成 `W_q, scale, zero_point`。
3. 比较 `Y_ref = X @ W.T` 与 `Y_q`。
4. 在 MoE block 中进一步比较 top-k ids、expert output 和 combined output。

## 参考来源

集中见 [sources.md](./sources.md)：GPTQ、AWQ、SmoothQuant、SpQR、OmniQuant、QuIP#、HQQ、AQLM、SqueezeLLM、LLM.int8、ZeroQuant、vLLM quantization docs。

## 方法清单

### RTN / naive group-wise quantization

**解决的问题：** 提供最简单的 post-training baseline。

**核心假设：** 只要 group 足够小，直接 round-to-nearest 的误差可以接受。

**数学目标：**

```text
W_q = round(W / s) + z
W_hat = s * (W_q - z)
```

**需要的校准数据：** 不需要，除非 scale 根据 activation 调整。

**影响哪些张量：** Linear weights。

**推理时 kernel 形态：** W4A16/W8A16 dequant GEMM。

**优点：** 实现最简单，适合作为 correctness baseline。

**缺点：** 不感知 activation、Hessian 或 outlier，低 bit 下误差大。

**是否适合 Qwen3 MoE W4A16：** 适合作为第一条 baseline，不适合作为最终质量方案。

### GPTQ

**解决的问题：** 降低 weight-only 量化导致的 layer output error。

**核心假设：** 用校准 activation 的二阶信息近似量化误差传播，逐列/逐块补偿已量化权重造成的误差。

**数学目标：**

```text
min || X @ W^T - X @ W_q^T ||_2^2
```

其中 `X` 是校准 activation。GPTQ 用近似 Hessian `H ~= X^T X` 描述输入方向的重要性，不要求实现者手推完整 Hessian，但需要知道“误差不是只看 weight 本身，而是看该 weight 作用到校准输入后的输出误差”。

**需要的校准数据：** 需要少量代表性 token activation。

**影响哪些张量：** Linear weights；常用于 W4A16/W3A16。

**推理时 kernel 形态：** GPTQ packed weight + dequant GEMM；具体 pack 格式由实现决定。

**优点：** weight-only 低 bit 质量强，工程生态成熟。

**缺点：** 量化过程比 RTN 慢；MoE expert 覆盖不均时校准不足。

**是否适合 Qwen3 MoE W4A16：** 适合，但要专门处理 expert-balanced calibration。

### AWQ

**解决的问题：** 保护对 activation 分布更重要的 weight channels，改善低 bit weight-only 量化。

**核心假设：** 不是所有权重同等重要；salient channels 应根据 activation 而不是只根据 weight magnitude 判断。

**数学目标：** 通过等价缩放降低 salient channel 的有效量化误差：

```text
Y = X @ W^T = (X / a) @ (a * W)^T
```

其中 `a` 是按 channel 搜索/估计的缩放因子。

**需要的校准数据：** 需要 activation statistics。

**影响哪些张量：** Linear weights 和与 channel 对应的 activation scaling。

**推理时 kernel 形态：** AWQ packed INT4 + dequant GEMM，可能融合 scaling。

**优点：** 不依赖反向传播，weight-only 工程友好。

**缺点：** 需要校准；MoE expert activation 分布差异可能要求 per-expert 统计。

**是否适合 Qwen3 MoE W4A16：** 很适合 expert weights，但 router 通常不优先量化。

### SmoothQuant

**解决的问题：** W8A8 中 activation outlier 难量化。

**核心假设：** weights 比 activations 更容易量化，可以把 activation 侧 outlier 压力迁移到 weight 侧。

**数学目标：**

```text
Y = X W = (X / s) (s W)
```

这里 `s` 是 channel-wise smoothing factor。注意本文档 PyTorch Linear 写作 `X @ W^T`，上式是论文常见矩阵方向，含义是等价变换。

**需要的校准数据：** 需要 activation max/统计。

**影响哪些张量：** activation 和 weight。

**推理时 kernel 形态：** W8A8 INT8 GEMM 或混合 smoothing kernel。

**优点：** 对 W8A8 很关键。

**缺点：** 比 W4A16 更改更多运行时路径；activation quantization 要求更高。

**是否适合 Qwen3 MoE W4A16：** 作为 W4A16 不是必需，但可借鉴其 channel scaling 思想。

### SpQR

**解决的问题：** 低 bit 量化中少量 outlier weights 造成大误差。

**核心假设：** 大部分权重可低 bit 量化，少数异常权重应以稀疏高精度形式单独保存。

**数学目标：**

```text
W ~= W_lowbit + W_sparse_outlier
```

**需要的校准数据：** 通常需要校准来识别敏感/outlier 结构。

**影响哪些张量：** Linear weights，另有 sparse outlier metadata。

**推理时 kernel 形态：** low-bit GEMM + sparse correction。

**优点：** 接近无损压缩能力强。

**缺点：** kernel 复杂，metadata 和 sparse path 可能带来 overhead。

**是否适合 Qwen3 MoE W4A16：** 可作为质量增强方向，不适合作为 nano-vLLM 第一版。

### OmniQuant

**解决的问题：** 手工 scale/clipping 在低 bit 下不够稳。

**核心假设：** clipping 和等价变换参数可以通过 block-wise error minimization 学到。

**数学目标：** 优化 learnable weight clipping 和 equivalent transformation，使 block output 接近原模型。

**需要的校准数据：** 需要少量校准样本。

**影响哪些张量：** weight、activation smoothing 参数。

**推理时 kernel 形态：** 可覆盖 W4A16、W4A4、W8A8 等，取决于导出格式。

**优点：** 低 bit 质量强。

**缺点：** 量化流程更重；实现复杂度高于 GPTQ/AWQ。

**是否适合 Qwen3 MoE W4A16：** 可作为后续质量优化，不作为最小实现。

### QuIP / QuIP#

**解决的问题：** 极低 bit weight-only quantization 中权重分布不适合直接标量量化。

**核心假设：** 通过 incoherence processing，例如 Hadamard 变换，可以让权重更适合量化；QuIP# 进一步使用 lattice codebook。

**数学目标：** 变换后量化，再逆变换，使整体层输出误差更小。

**需要的校准数据：** 版本不同；QuIP# 可结合少量 fine-tuning。

**影响哪些张量：** Linear weights 和变换 metadata。

**推理时 kernel 形态：** 需要支持变换/codebook 的特殊 kernel。

**优点：** 极低 bit 质量强。

**缺点：** kernel 与格式复杂，不适合第一版。

**是否适合 Qwen3 MoE W4A16：** 暂作为研究参考。

### HQQ

**解决的问题：** 在少校准或无校准条件下快速得到低 bit weight-only quantization。

**核心假设：** 通过 half-quadratic optimization 交替估计量化变量和 scale/zero 参数，可以避免昂贵校准。

**数学目标：** 最小化 weight reconstruction error，同时优化量化参数。

**需要的校准数据：** 通常不依赖大规模校准 activation。

**影响哪些张量：** Linear weights。

**推理时 kernel 形态：** low-bit dequant GEMM，取决于导出格式。

**优点：** 量化快，适合快速实验。

**缺点：** 对 MoE expert 的真实质量仍需逐模型验证。

**是否适合 Qwen3 MoE W4A16：** 可作为快速 baseline，质量待实测。

### AQLM / additive quantization

**解决的问题：** 2-3 bit 极限压缩下标量量化质量不足。

**核心假设：** 用多个 codebook 的加和表示权重块，比单一 scalar code 更强。

**数学目标：**

```text
W_block ~= C_1[idx_1] + C_2[idx_2] + ... + C_m[idx_m]
```

**需要的校准数据：** 通常需要优化 codebook，可使用校准/训练过程。

**影响哪些张量：** Linear weights、codebook、indices。

**推理时 kernel 形态：** codebook lookup + accumulate GEMM。

**优点：** 极低 bit 压缩强。

**缺点：** kernel 形态不同于普通 INT4，不适合快速接入。

**是否适合 Qwen3 MoE W4A16：** 不作为第一阶段。

### SqueezeLLM

**解决的问题：** 低 bit 量化中敏感权重和 outlier 导致的质量下降。

**核心假设：** Dense low-bit + sparse outlier 分解能更好利用内存预算。

**数学目标：**

```text
W ~= W_dense_lowbit + W_sparse_sensitive
```

**需要的校准数据：** 需要敏感度估计，常用二阶信息。

**影响哪些张量：** Linear weights 和 sparse metadata。

**推理时 kernel 形态：** low-bit GEMM + sparse correction。

**优点：** 单 batch generation 中可缓解 memory bandwidth bottleneck。

**缺点：** 稀疏 correction kernel 复杂。

**是否适合 Qwen3 MoE W4A16：** 可作为后续质量增强方向。

### LLM.int8()

**解决的问题：** 大模型 INT8 推理中 activation outlier 破坏精度。

**核心假设：** 大部分维度可以 INT8，少量 outlier feature 走 FP16 mixed-precision path。

**数学目标：** 将矩阵乘拆成 INT8 主路径和 FP16 outlier correction。

**需要的校准数据：** 可动态识别 outliers。

**影响哪些张量：** Linear activations 和 weights。

**推理时 kernel 形态：** INT8 matmul + FP16 outlier matmul。

**优点：** INT8 质量稳。

**缺点：** 不是 W4A16；双路径 kernel 对 serving 实现更复杂。

**是否适合 Qwen3 MoE W4A16：** 不直接适用，但 outlier 处理思想有价值。

### ZeroQuant

**解决的问题：** 大 Transformer 低成本 PTQ 和系统化部署。

**核心假设：** 细粒度硬件友好量化 + layer-by-layer distillation 可以减少质量损失。

**数学目标：** 层输出或 teacher/student block 输出对齐。

**需要的校准数据：** 需要校准/蒸馏数据。

**影响哪些张量：** weights、activations，视配置支持 INT8/INT4。

**推理时 kernel 形态：** INT8/W8A8 或混合低 bit kernels。

**优点：** 系统化考虑量化和后端。

**缺点：** 对 nano-vLLM 第一版过重。

**是否适合 Qwen3 MoE W4A16：** 作为工程参考，不作为最小路径。

### FP8 / W8A8 / W4A16

**解决的问题：** 不同部署目标下的内存、带宽、算力折中。

**核心假设：**

- `W4A16`：权重低 bit 是主要收益，activation 保持 BF16/FP16 简化接入。
- `W8A8`：权重和 activation 都量化，可更好利用 INT8 GEMM，但校准和 kernel 要求更高。
- `FP8`：浮点 8-bit，依赖 Hopper/Ada/部分 AMD 等硬件和框架支持，不等价于 INT8。

**数学目标：** 都是让低精度推理输出接近 BF16/FP16 baseline。

**需要的校准数据：** W4A16 取决于算法；W8A8/FP8 通常更依赖 activation scale。

**影响哪些张量：** W4A16 主要是 weights；W8A8/FP8 会影响 weights 和 activations。

**推理时 kernel 形态：** W4A16 dequant GEMM；W8A8 INT GEMM；FP8 GEMM。

**优点：** W4A16 最容易接入；W8A8/FP8 在合适硬件上吞吐更好。

**缺点：** W4A16 对 KV cache 无帮助；W8A8/FP8 接入更复杂。

**是否适合 Qwen3 MoE W4A16：** 第一阶段选 W4A16，保留 W8A8/FP8 作为后续路线。
