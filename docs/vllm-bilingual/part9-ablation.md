# Part 9: 消融研究 (Ablation Studies)

---

## 9.1 消融研究概述

### English (Original)

> **7. Ablation Studies**
>
> In this section, we study various aspects of vLLM and evaluate the design choices we make with ablation experiments.

### 中文翻译

> **7. 消融研究**
>
> 在本节中，我们研究 vLLM 的各个方面，并通过消融实验评估我们做出的设计选择。

---

## 9.2 内核微基准测试

### English (Original)

> **7.1 Kernel Microbenchmark**
>
> The dynamic block mapping in PagedAttention affects the performance of the GPU operations involving the stored KV cache, i.e., **block read/writes and attention**.

> Compared to the existing systems, our GPU kernels involve **extra overheads** of:
> 1. **Accessing the block table**
> 2. **Executing extra branches**
> 3. **Handling variable sequence lengths**

### 中文翻译

> **7.1 内核微基准测试**
>
> PagedAttention 中的动态块映射影响涉及存储 KV cache 的 GPU 操作的性能，即**块读/写和注意力**。

> 与现有系统相比，我们的 GPU 内核涉及**额外开销**：
> 1. **访问块表**
> 2. **执行额外分支**
> 3. **处理可变序列长度**

---

## 9.3 图 18a：注意力内核延迟

### Figure 18a 描述

> **Figure 18(a): Latency of attention kernels.**

**实验设置**：
- 对比 vLLM 与 FasterTransformer (FT)
- 批量大小：8 和 32
- 上下文长度：64 - 256 tokens

**结果**：
- PagedAttention 导致 **20-26% 更高**的注意力内核延迟
- 这是因为与高度优化的 FasterTransformer 实现相比存在额外开销

**关键观察**：
- 开销很小，因为它只影响注意力运算符，不影响模型中的其他运算符（如 Linear）
- 尽管 PagedAttention 有开销，vLLM 在端到端性能上仍然显著优于 FasterTransformer

### 中文翻译

> **图 18(a)：注意力内核延迟。**

---

## 9.4 块大小的影响

### English (Original)

> **7.2 Impact of Block Size**
>
> The choice of **block size** can have a substantial impact on the performance of vLLM.

> - **If the block size is too small**: vLLM may not fully utilize the GPU's parallelism for reading and processing KV cache
> - **If the block size is too large**: Internal fragmentation increases and the probability of sharing decreases

### 中文翻译

> **7.2 块大小的影响**
>
> **块大小**的选择可能对 vLLM 的性能产生重大影响。

> - **如果块大小太小**：vLLM 可能无法充分利用 GPU 的并行性来读取和处理 KV cache
> - **如果块大小太大**：内部碎片化增加，共享概率降低

---

## 9.5 图 18b：块大小与端到端延迟

### Figure 18b 描述

> **Figure 18(b): End-to-end latency with different block sizes.**

**实验设置**：
- 使用 ShareGPT 和 Alpaca 跟踪
- 基础采样
- 固定请求率
- 块大小范围：1 - 256

**ShareGPT 跟踪结果**：
- 块大小 **16 到 128** 导致最佳性能
- 较大块大小在长序列上表现良好

**Alpaca 跟踪结果**：
- 块大小 **16 和 32** 表现良好
- 更大的块大小显著降低性能
- 原因：序列变得比块大小更短

### 中文翻译

> **图 18(b)：不同块大小的端到端延迟。**

---

## 9.6 默认块大小的选择

### English (Original)

> In practice, we find that the **block size 16** is:
> - **Large enough to efficiently utilize the GPU**
> - **Small enough to avoid significant internal fragmentation in most workloads**

> Accordingly, **vLLM sets its default block size as 16**.

### 中文翻译

> 在实践中，我们发现**块大小 16**：
> - **足够大以有效利用 GPU**
> - **足够小以在大多数工作负载中避免显著的内部碎片化**

> 因此，**vLLM 将其默认块大小设置为 16**。

---

## 9.7 交换与重计算的比较

### English (Original)

> **7.3 Comparing Recomputation and Swapping**
>
> vLLM supports both **recomputation** and **swapping** as its recovery mechanisms.

> To understand the tradeoffs between the two methods, we evaluate their:
> 1. **End-to-end performance**
> 2. **Microbenchmark their overheads**

### 中文翻译

> **7.3 交换与重计算的比较**
>
> vLLM 支持**重计算**和**交换**作为其恢复机制。

> 为了理解两种方法之间的权衡，我们评估它们的：
> 1. **端到端性能**
> 2. **微基准测试开销**

---

## 9.8 图 19a：微基准测试

### Figure 19a 描述

> **Figure 19(a): Overhead of recomputation and swapping for different block sizes.**

**实验结果**：

| 块大小 | 重计算 | 换入 | 换出 | 换入 + 换出 |
|--------|--------|------|------|------------|
| 1 | ~20ms | ~140ms | ~80ms | ~220ms |
| 16 | ~20ms | ~40ms | ~25ms | ~65ms |
| 64 | ~20ms | ~25ms | ~18ms | ~43ms |
| 256 | ~20ms | ~22ms | ~16ms | ~38ms |

**关键发现**：
1. **交换在小块大小时开销过高**
   - 小块大小导致 CPU 和 GPU 之间大量小数据传输
   - 限制了有效的 PCIe 带宽

2. **重计算开销在不同块大小下保持恒定**
   - 重计算不使用 KV 块
   - 因此块大小不影响重计算性能

3. **结论**：
   - 块大小小时，重计算更高效
   - 块大小大时，交换更高效
   - 重计算开销从不超过交换延迟的 20%

### 中文翻译

> **图 19(a)：不同块大小的重计算和交换开销。**

---

## 9.9 图 19b：端到端性能

### Figure 19b 描述

> **Figure 19(b): Performance when serving OPT-13B with the ShareGPT traces at the same request rate.**

**实验设置**：
- 模型：OPT-13B
- 工作负载：ShareGPT 跟踪
- 相同请求率
- 块大小范围：1 - 256

**关键发现**：
- 对于中等块大小（16 到 64），两种方法表现出**相当的端到端性能**
- 对于小块大小（1-8），重计算明显优于交换
- 对于大块大小（128-256），交换略优于重计算

### 中文翻译

> **图 19(b)：使用 ShareGPT 跟踪在相同请求率下服务 OPT-13B 的性能。**

---

## 9.10 消融研究总结

### 内核开销

| 指标 | 结果 |
|------|------|
| 注意力内核延迟增加 | 20-26% |
| 端到端影响 | 正面（内存效率提升远超内核开销） |

### 块大小选择

| 块大小范围 | 适用场景 | 问题 |
|------------|----------|------|
| 1-8 | - | GPU 并行性差 |
| **16-128** | **最佳范围** | - |
| 256+ | 长序列 | 内部碎片高、共享概率低 |

### 恢复策略选择

| 条件 | 推荐策略 |
|------|----------|
| 小块大小（1-8） | 重计算 |
| 中等块大小（16-64） | 两者相当 |
| 大块大小（128+） | 交换 |

---

## 9.11 设计权衡总结

### 块大小权衡

```
小块大小 (1-8)          中等块大小 (16-64)          大块大小 (128+)
    |                        |                          |
    v                        v                          v
低内部碎片    ←───────────  平衡  ───────────→  高 GPU 并行性
高 GPU 开销                           低内部碎片
低共享概率                            高共享概率
```

### 恢复策略权衡

```
重计算                          交换
    |                            |
    v                            v
无需 CPU 内存    ←───────────  需要 CPU 内存
恒定开销                      带宽依赖
小块大小更优                  大块大小更优
```

---

## 导航

- **上一部分**: [Part 8 - 评估](part8-evaluation.md)
- **下一部分**: [Part 10 - 讨论与相关工作](part10-discussion.md)
- **返回目录**: [README.md](README.md)
