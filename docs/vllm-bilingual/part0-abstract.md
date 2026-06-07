# Part 0: 摘要 (Abstract)

---

## 0.1 问题背景

### English (Original)

> High throughput serving of large language models (LLMs) requires batching sufficiently many requests at a time. However, existing systems struggle because the key-value cache (KV cache) memory for each request is huge and grows and shrinks dynamically.

### 中文翻译

> 大语言模型 (LLM) 的高吞吐量服务需要同时批量处理足够多的请求。然而，现有系统面临困难，因为每个请求的键值缓存 (KV cache) 内存巨大，并且动态增长和收缩。

---

## 0.2 内存管理问题

### English (Original)

> When managed inefficiently, this memory can be significantly wasted by fragmentation and redundant duplication, limiting the batch size.

### 中文翻译

> 当管理效率低下时，这些内存可能因碎片化和冗余复制而被显著浪费，从而限制批量大小。

---

## 0.3 解决方案：PagedAttention

### English (Original)

> To address this problem, we propose **PagedAttention**, an attention algorithm inspired by the classical virtual memory and paging techniques in operating systems.

### 中文翻译

> 为了解决这个问题，我们提出了 **PagedAttention**，一种受操作系统中经典虚拟内存和分页技术启发的注意力算法。

---

## 0.4 vLLM 系统

### English (Original)

> On top of it, we build **vLLM**, an LLM serving system that achieves:
> 1. **Near-zero waste in KV cache memory**
> 2. **Flexible sharing of KV cache within and across requests to further reduce memory usage**

### 中文翻译

> 在此基础上，我们构建了 **vLLM**，一个 LLM 服务系统，实现了：
> 1. **KV cache 内存几乎零浪费**
> 2. **请求内部和跨请求的灵活 KV cache 共享，进一步减少内存使用**

---

## 0.5 性能提升

### English (Original)

> Our evaluations show that **vLLM improves the throughput of popular LLMs by 2-4× with the same level of latency** compared to the state-of-the-art systems, such as FasterTransformer and Orca.

> The improvement is more pronounced with **longer sequences, larger models, and more complex decoding algorithms**.

### 中文翻译

> 我们的评估表明，**vLLM 将流行 LLM 的吞吐量提高了 2-4 倍**，同时保持相同的延迟水平，与 FasterTransformer 和 Orca 等最先进的系统相比。

> 这种改进在**更长的序列、更大的模型和更复杂的解码算法**中更为明显。

---

## 0.6 核心贡献总结

| 贡献 | 描述 |
|------|------|
| **问题识别** | 现有系统 KV cache 管理效率低，内存浪费严重 |
| **PagedAttention** | 借鉴 OS 分页技术，允许非连续内存存储 KV cache |
| **vLLM 系统** | 实现近零内存浪费和灵活的 KV cache 共享 |
| **性能提升** | 2-4× 吞吐量提升，相同延迟 |
| **开源贡献** | 代码公开可用，地址：https://github.com/vllm-project/vllm |

---

## 0.7 关键术语

| 术语 | 英文 | 解释 |
|------|------|------|
| KV Cache | Key-Value Cache | Transformer 注意力机制中的键值缓存 |
| PagedAttention | Paged Attention | 分页注意力算法 |
| Fragmentation | 碎片化 | 内存分配中的浪费现象 |
| Throughput | 吞吐量 | 单位时间处理的请求数量 |
| Latency | 延迟 | 单个请求的响应时间 |

---

## 导航

- **下一部分**: [Part 1 - 引言](part1-introduction.md)
- **返回目录**: [README.md](README.md)
