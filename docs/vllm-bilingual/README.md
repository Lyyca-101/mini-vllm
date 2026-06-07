# vLLM: Efficient Memory Management for Large Language Model Serving with PagedAttention

> **论文**: Efficient Memory Management for Large Language Model Serving with PagedAttention
> **作者**: Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica
> **机构**: UC Berkeley, Stanford University, UC San Diego
> **来源**: SOSP '23, October 23–26, 2023, Koblenz, Germany
> **开源代码**: https://github.com/vllm-project/vllm

---

## 目录结构

| 部分 | 标题 | 内容概要 |
|------|------|----------|
| [Part 0](part0-abstract.md) | 摘要 | PagedAttention 核心思想、vLLM 系统概述 |
| [Part 1](part1-introduction.md) | 引言 | LLM 服务挑战、内存管理问题、研究动机 |
| [Part 2](part2-background.md) | 背景 | Transformer 架构、自回归生成、批处理技术 |
| [Part 3](part3-memory-challenges.md) | 内存挑战 | KV cache 问题、现有系统的内存浪费 |
| [Part 4](part4-method-pagedattention.md) | 方法：PagedAttention | 分页注意力算法、块级内存管理 |
| [Part 5](part5-method-kv-cache.md) | 方法：KV Cache 管理 | 块表映射、虚拟内存类比 |
| [Part 6](part6-method-decoding.md) | 方法：解码与调度 | 并行采样、束搜索、共享前缀、抢占调度 |
| [Part 7](part7-implementation.md) | 实现 | 内核优化、解码算法支持 |
| [Part 8](part8-evaluation.md) | 评估 | 性能基准测试、吞吐量对比 |
| [Part 9](part9-ablation.md) | 消融研究 | 内核性能、块大小影响、交换与重计算 |
| [Part 10](part10-discussion.md) | 讨论与相关工作 | 技术局限性、与已有系统对比 |
| [Part 11](part11-conclusion.md) | 结论 | 主要贡献、未来方向 |

---

## 核心概念速查

### PagedAttention 核心思想

借鉴操作系统的**虚拟内存**和**分页**技术来管理 LLM 服务中的 KV cache：

| OS 概念 | vLLM 对应 |
|---------|-----------|
| 页 (Page) | KV 块 (KV Block) |
| 字节 (Byte) | Token |
| 进程 (Process) | 请求 (Request) |
| 页表 (Page Table) | 块表 (Block Table) |
| 写时复制 (Copy-on-Write) | 共享块机制 |

### KV Cache 计算公式

对于单个 token 的 KV cache 大小：

```
KV Cache Size = 2 × hidden_size × num_layers × bytes_per_element
```

**示例（OPT-13B）**：
- Hidden size: 5120
- Layers: 40
- FP16: 2 bytes
- **单 token KV cache**: 2 × 5120 × 40 × 2 = **800 KB**
- **2048 tokens 请求**: 800 KB × 2048 = **1.6 GB**

### PagedAttention 块级计算

```
A_ij = exp(q_i^T K_j / √d) / Σ_{t=1}^{⌈i/B⌉} exp(q_i^T K_t / √d)
o_i = Σ_{j=1}^{⌈i/B⌉} V_j A_ij^T
```

其中：
- B: 块大小（Block Size，默认 16）
- K_j, V_j: 第 j 个 KV 块
- A_ij: 第 j 个块上的注意力分数向量

### 内存浪费来源

| 浪费类型 | 描述 | 现有系统 | vLLM |
|----------|------|----------|------|
| **预留** | 为未来 token 预留空间 | 大量预留 | 按需分配 |
| **内部碎片** | 实际长度 < 最大长度 | 严重 | 限制在一个块内 |
| **外部碎片** | 不同大小块分配 | 严重 | 无（块大小固定） |

**实验数据**：
- Orca (Max): 仅 20.4% 内存用于实际 token 状态
- vLLM: 96.3% 内存用于实际 token 状态

### 图表解读指南

#### 图 1: 内存布局
- **左图**: 模型参数占 65%，KV cache 占 >30%
- **右图**: vLLM 平滑了 KV cache 增长曲线，提升吞吐量

#### 图 3: 现有系统内存管理
- 预留 slots、内部碎片、外部碎片三种浪费
- 同一 token 在不同位置有不同 KV cache

#### 图 5-6: PagedAttention 示例
- KV 块可存储在非连续物理内存
- 块表映射逻辑块到物理块

#### 图 8: 并行采样
- 共享 prompt 的 KV cache
- 写时复制机制处理分歧

#### 图 9: 束搜索
- 动态共享模式
- 引用计数管理块生命周期

---

## 性能提升总结

### 基础采样（ShareGPT 数据集）

| 模型 | vLLM vs Orca (Oracle) | vLLM vs Orca (Max) | vLLM vs FasterTransformer |
|------|----------------------|--------------------|---------------------------|
| OPT-13B | 2.2× | 4.3× | 22× |
| OPT-66B | 1.7× | 2.7× | - |
| OPT-175B | 2.7× | 8× | - |

### 并行采样和束搜索

| 场景 | 内存节省 | 性能提升 |
|------|----------|----------|
| 并行采样 (6 序列) | 9.8% | 1.5× |
| 束搜索 (宽度 6) | 55.2% | 2.3× |

### 共享前缀

| 前缀类型 | vLLM vs Orca (Oracle) |
|----------|----------------------|
| 1-shot (80 tokens) | 1.67× |
| 5-shot (341 tokens) | 3.58× |

---

## 关键设计决策

### 块大小选择

| 块大小 | 优点 | 缺点 |
|--------|------|------|
| 小 (1-8) | 低碎片 | GPU 并行性差 |
| 中 (16-128) | 平衡 | - |
| 大 (256+) | GPU 并行性好 | 高碎片、共享概率低 |

**默认值**: 16（平衡 GPU 利用率和内存碎片）

### 抢占恢复策略

| 策略 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| **交换** | 恢复快 | PCIe 带宽限制 | 大块大小 |
| **重计算** | 无需额外带宽 | 计算开销 | 小块大小 |

---

## 系统架构

```
                    ┌─────────────────┐
                    │   Scheduler     │
                    │  (Centralized)  │
                    └────────┬────────┘
                             │
                    ┌────────┴────────┐
                    │ KV Cache Manager│
                    │  Block Tables   │
                    └────────┬────────┘
                             │
         ┌───────────────────┼───────────────────┐
         │                   │                   │
    ┌────┴────┐         ┌────┴────┐         ┌────┴────┐
    │ Worker 0│         │ Worker 1│         │Worker N-1│
    │Shard 0  │         │Shard 1  │         │Shard N-1│
    │Cache    │         │Cache    │         │Cache    │
    │Engine   │         │Engine   │         │Engine   │
    └─────────┘         └─────────┘         └─────────┘
```

---

## 阅读建议

### 初次阅读顺序

1. **Part 0** → 了解论文概要
2. **Part 1** → 理解问题背景
3. **Part 2** → 掌握 LLM 基础知识
4. **Part 3** → 了解内存管理挑战
5. **Part 4-6** → 学习 PagedAttention 方法
6. **Part 8** → 查看实验结果
7. **Part 11** → 总结关键发现

### 实践者阅读顺序

1. **Part 4** → 学习 PagedAttention 算法
2. **Part 5** → 理解 KV Cache 管理
3. **Part 7** → 了解实现细节
4. **Part 9** → 理解设计权衡
5. **Part 6** → 学习调度策略

---

## 相关资源

- [vLLM GitHub Repository](https://github.com/vllm-project/vllm)
- [vLLM Documentation](https://vllm.readthedocs.io/)
- [FlashAttention Paper](https://arxiv.org/abs/2205.14135)
- [Orca Paper (OSDI '22)](https://www.usenix.org/conference/osdi22/presentation/yu-gyeong-in)

---

## 版本信息

- 创建日期：2026-03-21
- 基于论文：SOSP '23, October 2023
- 格式：中英文对照，按原文结构分节
