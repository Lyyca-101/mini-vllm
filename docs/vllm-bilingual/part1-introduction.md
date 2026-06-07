# Part 1: 引言 (Introduction)

---

## 1.1 LLM 的兴起与应用

### English (Original)

> The emergence of large language models (LLMs) like GPT and PaLM have enabled new applications such as **programming assistants** and **universal chatbots** that are starting to profoundly impact our work and daily routines.

> Many cloud companies are racing to provide these applications as hosted services.

### 中文翻译

> GPT 和 PaLM 等大语言模型 (LLM) 的兴起使得**编程助手**和**通用聊天机器人**等新应用成为可能，这些应用开始深刻影响我们的工作和日常生活。

> 许多云计算公司正在竞相将这些应用作为托管服务提供。

---

## 1.2 服务成本问题

### English (Original)

> However, running these applications is very expensive, requiring a large number of hardware accelerators such as GPUs.

> According to recent estimates, **processing an LLM request can be 10× more expensive than a traditional keyword query**.

> Given these high costs, **increasing the throughput—and hence reducing the cost per request—of LLM serving systems is becoming more important**.

### 中文翻译

> 然而，运行这些应用非常昂贵，需要大量硬件加速器，如 GPU。

> 根据最近的估计，**处理一个 LLM 请求的成本可能是传统关键词查询的 10 倍**。

> 鉴于这些高成本，**提高 LLM 服务系统的吞吐量——从而降低每个请求的成本——正变得越来越重要**。

---

## 1.3 LLM 架构与自回归生成

### English (Original)

> At the core of LLMs lies an **autoregressive Transformer model**. This model generates words (tokens), **one at a time**, based on the input (prompt) and the previous sequence of the output's tokens it has generated so far.

> For each request, this expensive process is repeated until the model outputs a termination token.

> This sequential generation process makes the workload **memory-bound**, underutilizing the computation power of GPUs and limiting the serving throughput.

### 中文翻译

> LLM 的核心是**自回归 Transformer 模型**。该模型根据输入（prompt）和迄今为止生成的输出 token 序列，**逐个**生成词（token）。

> 对于每个请求，这个昂贵的过程会重复进行，直到模型输出终止 token。

> 这种顺序生成过程使工作负载成为**内存受限**的，未能充分利用 GPU 的计算能力，限制了服务吞吐量。

---

## 1.4 批处理与内存管理

### English (Original)

> **Improving the throughput is possible by batching multiple requests together.**

> However, to process many requests in a batch, **the memory space for each request should be efficiently managed**.

### 中文翻译

> **通过将多个请求批处理在一起可以提高吞吐量。**

> 然而，要在一个批次中处理多个请求，**每个请求的内存空间应该被高效管理**。

---

## 1.5 图 1 说明：内存分布

### Figure 1 描述

> **Figure 1: Left: Memory layout when serving an LLM with 13B parameters on NVIDIA A100. The parameters (gray) persist in GPU memory throughout serving. The memory for the KV cache (red) is (de)allocated per serving request. A small amount of memory (yellow) is used ephemerally for activation. Right: vLLM smooths out the rapid growth curve of KV cache memory seen in existing systems, leading to a notable boost in serving throughput.**

**左图 - 内存分布**：
- **模型参数（灰色）**：约 65% 内存，服务期间持续存在
- **KV cache（红色）**：接近 30% 内存，每个请求动态分配/释放
- **其他（黄色）**：少量内存用于激活等临时数据

**右图 - 吞吐量对比**：
- 现有系统：KV cache 内存快速增长，限制批量大小
- vLLM：平滑增长曲线，显著提升吞吐量

---

## 1.6 KV Cache 的重要性

### English (Original)

> Since the model weights are constant and the activations only occupy a small fraction of the GPU memory, **the way the KV cache is managed is critical in determining the maximum batch size**.

> When managed inefficiently, the KV cache memory can significantly limit the batch size and consequently the throughput of the LLM, as illustrated in Fig. 1 (right).

### 中文翻译

> 由于模型权重是恒定的，激活只占用 GPU 内存的一小部分，**KV cache 的管理方式对于确定最大批量大小至关重要**。

> 当管理效率低下时，KV cache 内存会显著限制批量大小，从而限制 LLM 的吞吐量，如图 1（右）所示。

---

## 1.7 现有系统的问题

### English (Original)

> In this paper, we observe that existing LLM serving systems fall short of managing the KV cache memory efficiently.

> This is mainly because **they store the KV cache of a request in contiguous memory space**, as most deep learning frameworks require tensors to be stored in contiguous memory.

### 中文翻译

> 在本文中，我们观察到现有的 LLM 服务系统未能高效管理 KV cache 内存。

> 这主要是因为**它们将请求的 KV cache 存储在连续的内存空间中**，因为大多数深度学习框架要求张量存储在连续内存中。

---

## 1.8 KV Cache 的独特特性

### English (Original)

> However, unlike the tensors in the traditional deep learning workloads, **the KV cache has unique characteristics**:
> 1. It **dynamically grows and shrinks over time** as the model generates new tokens
> 2. Its **lifetime and length are not known a priori**

### 中文翻译

> 然而，与传统深度学习工作负载中的张量不同，**KV cache 具有独特的特性**：
> 1. 它随着模型生成新 token 而**动态增长和收缩**
> 2. 它的**生命周期和长度不是预先知道的**

---

## 1.9 两种低效性

### 问题一：内存碎片化

### English (Original)

> First, the existing systems suffer from **internal and external memory fragmentation**.

> To store the KV cache of a request in contiguous space, they **pre-allocate a contiguous chunk of memory with the request's maximum length** (e.g., 2048 tokens).

> This can result in **severe internal fragmentation**, since the request's actual length can be much shorter than its maximum length.

> Moreover, **external memory fragmentation can also be significant**, since the pre-allocated size can be different for each request.

### 中文翻译

> 首先，现有系统存在**内部和外部内存碎片化**问题。

> 为了将请求的 KV cache 存储在连续空间中，它们**根据请求的最大长度预分配连续内存块**（例如，2048 个 token）。

> 这可能导致**严重的内部碎片化**，因为请求的实际长度可能远短于其最大长度。

> 此外，**外部内存碎片化也可能很严重**，因为每个请求的预分配大小可能不同。

### 问题二：无法共享内存

### English (Original)

> Second, the existing systems **cannot exploit the opportunities for memory sharing**.

> LLM services often use advanced decoding algorithms, such as parallel sampling and beam search, that generate multiple outputs per request.

> In these scenarios, the request consists of multiple sequences that can **partially share their KV cache**.

> However, memory sharing is not possible in the existing systems because **the KV cache of the sequences is stored in separate contiguous spaces**.

### 中文翻译

> 其次，现有系统**无法利用内存共享的机会**。

> LLM 服务通常使用高级解码算法，如并行采样和束搜索，这些算法为每个请求生成多个输出。

> 在这些场景中，请求由多个序列组成，这些序列可以**部分共享它们的 KV cache**。

> 然而，在现有系统中内存共享是不可能的，因为**序列的 KV cache 存储在单独的连续空间中**。

---

## 1.10 图 2 说明：内存浪费统计

### Figure 2 描述

> **Figure 2: Average percentage of memory wastes in different LLM serving systems during the experiment.**

**实验数据**：

| 系统 | 实际 Token 状态 | 预留 | 内部碎片 | 外部碎片及其他 |
|------|-----------------|------|----------|----------------|
| Orca (Max) | 20.4% | 26.8% | 13.3% | 39.5% |
| Orca (Pow2) | 13.6% | 41.6% | 17.9% | 26.9% |
| Orca (Oracle) | 57.3% | - | - | 42.7% |
| **vLLM** | **96.3%** | - | 3.7% | - |

**关键发现**：现有系统中只有 20.4%-57.3% 的 KV cache 内存用于存储实际的 token 状态。

---

## 1.11 PagedAttention 解决方案

### English (Original)

> To address the above limitations, we propose **PagedAttention**, an attention algorithm inspired by the operating system's (OS) solution to memory fragmentation and sharing: **virtual memory with paging**.

> PagedAttention **divides the request's KV cache into blocks**, each of which can contain the attention keys and values of a fixed number of tokens.

> In PagedAttention, the blocks for the KV cache are **not necessarily stored in contiguous space**.

### 中文翻译

> 为了解决上述限制，我们提出了 **PagedAttention**，这是一种受操作系统 (OS) 解决内存碎片化和共享问题的方案启发的注意力算法：**带分页的虚拟内存**。

> PagedAttention **将请求的 KV cache 划分为块**，每个块可以包含固定数量 token 的注意力键和值。

> 在 PagedAttention 中，KV cache 的块**不一定存储在连续空间中**。

---

## 1.12 与 OS 的类比

### English (Original)

> Therefore, we can manage the KV cache in a more flexible way as in OS's virtual memory: **one can think of blocks as pages, tokens as bytes, and requests as processes**.

> This design:
> - **Alleviates internal fragmentation** by using relatively small blocks and allocating them on demand
> - **Eliminates external fragmentation** as all blocks have the same size
> - **Enables memory sharing** at the granularity of a block

### 中文翻译

> 因此，我们可以像 OS 的虚拟内存一样以更灵活的方式管理 KV cache：**可以将块视为页，token 视为字节，请求视为进程**。

> 这种设计：
> - 通过使用相对较小的块并按需分配来**减轻内部碎片化**
> - 由于所有块大小相同，**消除了外部碎片化**
> - 在块的粒度上**实现内存共享**

---

## 1.13 vLLM 系统概述

### English (Original)

> In this work, we build **vLLM**, a high-throughput distributed LLM serving engine on top of PagedAttention that achieves **near-zero waste in KV cache memory**.

> vLLM uses **block-level memory management** and **preemptive request scheduling** that are co-designed with PagedAttention.

> vLLM supports popular LLMs such as GPT, OPT, and LLaMA with varying sizes, including the ones exceeding the memory capacity of a single GPU.

### 中文翻译

> 在这项工作中，我们构建了 **vLLM**，这是一个基于 PagedAttention 的高吞吐量分布式 LLM 服务引擎，实现了 **KV cache 内存的几乎零浪费**。

> vLLM 使用与 PagedAttention 协同设计的**块级内存管理**和**抢占式请求调度**。

> vLLM 支持流行的 LLM，如 GPT、OPT 和 LLaMA，具有不同的大小，包括超过单个 GPU 内存容量的模型。

---

## 1.14 论文贡献

### English (Original)

> In summary, we make the following contributions:
>
> - We **identify the challenges in memory allocation** in serving LLMs and **quantify their impact** on serving performance.
> - We propose **PagedAttention**, an attention algorithm that operates on KV cache stored in non-contiguous paged memory, which is inspired by the virtual memory and paging in OS.
> - We **design and implement vLLM**, a distributed LLM serving engine built on top of PagedAttention.
> - We **evaluate vLLM** on various scenarios and demonstrate that it substantially outperforms the previous state-of-the-art solutions such as FasterTransformer and Orca.

### 中文翻译

> 总之，我们做出以下贡献：
>
> - 我们**识别了服务 LLM 中内存分配的挑战**并**量化了它们对服务性能的影响**。
> - 我们提出了 **PagedAttention**，一种在非连续分页内存中存储的 KV cache 上操作的注意力算法，其灵感来自 OS 中的虚拟内存和分页。
> - 我们**设计并实现了 vLLM**，一个基于 PagedAttention 构建的分布式 LLM 服务引擎。
> - 我们在各种场景下**评估了 vLLM**，并证明它显著优于以前的最先进解决方案，如 FasterTransformer 和 Orca。

---

## 导航

- **上一部分**: [Part 0 - 摘要](part0-abstract.md)
- **下一部分**: [Part 2 - 背景](part2-background.md)
- **返回目录**: [README.md](README.md)
