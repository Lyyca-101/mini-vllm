# Part 4: 方法 - PagedAttention (Method: PagedAttention)

---

## 4.1 方法概述

### English (Original)

> **4. Method**
>
> In this work, we develop a new attention algorithm, **PagedAttention**, and build an LLM serving engine, **vLLM**, to tackle the challenges outlined in §3.

> The architecture of vLLM is shown in Fig. 4. vLLM adopts a **centralized scheduler** to coordinate the execution of distributed GPU workers.

> The **KV cache manager** effectively manages the KV cache in a paged fashion, enabled by PagedAttention. Specifically, the KV cache manager manages the physical KV cache memory on the GPU workers through the instructions sent by the centralized scheduler.

> Next, We describe the PagedAttention algorithm in **§4.1**. With that, we show the design of the KV cache manager in **§4.2** and how it facilitates PagedAttention in **§4.3**, respectively. Then, we show how this design facilitates effective memory management for various decoding methods (**§4.4**) and handles the variable length input and output sequences (**§4.5**). Finally, we show how the system design of vLLM works in a distributed setting (**§4.6**).

### 中文翻译

> **4. 方法**
>
> 在这项工作中，我们开发了一种新的注意力算法 **PagedAttention**，并构建了一个 LLM 服务引擎 **vLLM**，以解决 §3 中概述的挑战。

> vLLM 的架构如图 4 所示。vLLM 采用**集中式调度器**来协调分布式 GPU 工作器的执行。

> **KV cache 管理器**以分页方式有效地管理 KV cache，这由 PagedAttention 启用。具体来说，KV cache 管理器通过集中式调度器发送的指令来管理 GPU 工作器上的物理 KV cache 内存。

> 接下来，我们在 **§4.1** 中描述 PagedAttention 算法。在此基础上，我们分别在 **§4.2** 中展示 KV cache 管理器的设计，以及在 **§4.3** 中展示它如何支持 PagedAttention。然后，我们展示该设计如何为各种解码方法（**§4.4**）实现有效的内存管理，以及如何处理可变长度的输入和输出序列（**§4.5**）。最后，我们展示 vLLM 的系统设计如何在分布式环境中工作（**§4.6**）。

---

## 4.2 图 4 说明：vLLM 系统架构

### Figure 4 描述

> **Figure 4: vLLM system overview.**

**系统组件**：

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
         │                   │                   │
    ┌────┴────┐         ┌────┴────┐         ┌────┴────┐
    │  CPU    │         │  CPU    │         │  CPU    │
    │ Block   │         │ Block   │         │ Block   │
    │Allocator│         │Allocator│         │Allocator│
    └─────────┘         └─────────┘         └─────────┘
```

**关键组件**：
- **Scheduler**: 集中式调度器，协调请求执行
- **KV Cache Manager**: 管理块表和内存分配
- **Workers**: 分布式 GPU 工作器，执行模型推理
- **Block Allocators**: GPU 和 CPU 块分配器

---

## 4.3 PagedAttention 算法

### English (Original)

> **4.1 PagedAttention**
>
> To address the memory challenges in §3, we introduce **PagedAttention**, an attention algorithm inspired by the classic idea of **paging** in operating systems.

> Unlike the traditional attention algorithms, PagedAttention **allows storing continuous keys and values in non-contiguous memory space**.

### 中文翻译

> **4.1 PagedAttention**
>
> 为了解决 §3 中的内存挑战，我们引入了 **PagedAttention**，这是一种受操作系统中经典**分页**思想启发的注意力算法。

> 与传统的注意力算法不同，PagedAttention **允许将连续的键和值存储在非连续的内存空间中**。

---

## 4.4 KV 块的概念

### English (Original)

> Specifically, PagedAttention **partitions the KV cache of each sequence into KV blocks**.

> Each block contains the key and value vectors for a **fixed number of tokens**, which we denote as **KV block size (B)**.

> Denote the key block $K_j = (k_{(j-1)B+1}, ..., k_{jB})$ and value block $V_j = (v_{(j-1)B+1}, ..., v_{jB})$.

### 中文翻译

> 具体来说，PagedAttention **将每个序列的 KV cache 划分为 KV 块**。

> 每个块包含**固定数量 token** 的键和值向量，我们将其表示为 **KV 块大小 (B)**。

> 将键块表示为 $K_j = (k_{(j-1)B+1}, ..., k_{jB})$，值块表示为 $V_j = (v_{(j-1)B+1}, ..., v_{jB})$。

---

## 4.4.1 KV 块管理策略（Footnote）

### English (Original)

> **Footnote 1**: In Transformer, each token has a set of key and value vectors across layers and attention heads within a layer.

> All the key and value vectors can be **managed together within a single KV block**, or the key and value vectors at different heads and layers can **each have a separate block and be managed in separate block tables**.

> **The two designs have no performance difference and we choose the second one for easy implementation.**

### 中文翻译

> **脚注 1**：在 Transformer 中，每个 token 在层内和注意力头之间有一组键和值向量。

> 所有的键和值向量可以**在单个 KV 块中一起管理**，或者不同头和层的键和值向量可以**各自有单独的块并在单独的块表中管理**。

> **这两种设计没有性能差异，我们选择第二种以便于实现。**

---

## 4.5 块级注意力计算

### English (Original)

> The attention computation in Eq. 4 can be transformed into the following **block-wise computation**:

$$A_{ij} = \frac{\exp(q_i^\top K_j / \sqrt{d})}{\sum_{t=1}^{\lceil i/B \rceil} \exp(q_i^\top K_t / \sqrt{d})}, \quad o_i = \sum_{j=1}^{\lceil i/B \rceil} V_j A_{ij}^\top$$

> where $A_{ij} = (a_{i,(j-1)B+1}, ..., a_{i,jB})$ is the row vector of attention score on $j$-th KV block.

### 中文翻译

> 方程 4 中的注意力计算可以转换为以下**块级计算**：

> 其中 $A_{ij} = (a_{i,(j-1)B+1}, ..., a_{i,jB})$ 是第 $j$ 个 KV 块上的注意力分数行向量。

---

## 4.5.1 PagedAttention 执行细节

### English (Original)

> During the attention computation, the PagedAttention kernel identifies and fetches different KV blocks separately.

> We show an example of PagedAttention in Fig. 5: The key and value vectors are spread across three blocks, and the three blocks are not contiguous on the physical memory.

> At each time, the kernel multiplies the query vector $q_i$ of the query token ("forth") and the key vectors $K_j$ in a block (e.g., key vectors of "Four score and seven" for block 0) to compute the attention score $A_{ij}$, and later multiplies $A_{ij}$ with the value vectors $V_j$ in a block to derive the final attention output $o_i$.

### 中文翻译

> 在注意力计算过程中，PagedAttention 内核分别识别和获取不同的 KV 块。

> 我们在图 5 中展示了 PagedAttention 的一个示例：键和值向量分布在三个块中，这三个块在物理内存中不连续。

> 每次内核将查询 token（"forth"）的查询向量 $q_i$ 与块中的键向量 $K_j$（例如，块 0 的 "Four score and seven" 的键向量）相乘以计算注意力分数 $A_{ij}$，然后将 $A_{ij}$ 与块中的值向量 $V_j$ 相乘以获得最终的注意力输出 $o_i$。

---

## 4.6 PagedAttention 执行过程

### English (Original)

> During the attention computation, the PagedAttention kernel **identifies and fetches different KV blocks separately**.

### 中文翻译

> 在注意力计算过程中，PagedAttention 内核**分别识别和获取不同的 KV 块**。

---

## 4.7 图 5 说明：PagedAttention 示例

### Figure 5 描述

> **Figure 5: Illustration of the PagedAttention algorithm, where the attention key and values vectors are stored as non-contiguous blocks in the memory.**

**示例场景**：
- Query token: "forth"
- Key/Value vectors 分布在 3 个非连续块中

```
Query vector: q_i (for token "forth")

Block 0: "Four score and seven"     (物理地址: 0x1000)
Block 1: "years ago our fathers"    (物理地址: 0x2000)
Block 2: "brought"                  (物理地址: 0x3000)

计算过程:
1. q_i × Block 0 → A_i0 (注意力分数)
2. q_i × Block 1 → A_i1
3. q_i × Block 2 → A_i2
4. Sum(V_j × A_ij^T) → o_i (输出)
```

**关键特点**：
- 块在物理内存中**非连续**存储
- 内核逐块执行注意力计算
- 对应用程序透明

---

## 4.8 PagedAttention 的优势

### English (Original)

> In summary, the PagedAttention algorithm **allows the KV blocks to be stored in non-contiguous physical memory**, which enables more flexible paged memory management in vLLM.

### 中文翻译

> 总之，PagedAttention 算法**允许 KV 块存储在非连续的物理内存中**，这使 vLLM 中更灵活的分页内存管理成为可能。

---

## 4.9 与传统注意力对比

| 特性 | 传统注意力 | PagedAttention |
|------|------------|----------------|
| **内存布局** | 连续 | 非连续（分页） |
| **内存分配** | 预分配最大长度 | 按需分配 |
| **内部碎片** | 严重 | 限制在一个块内 |
| **外部碎片** | 存在 | 无（块大小固定） |
| **内存共享** | 不支持 | 块级共享 |
| **灵活性** | 低 | 高 |

---

## 导航

- **上一部分**: [Part 3 - 内存挑战](part3-memory-challenges.md)
- **下一部分**: [Part 5 - 方法：KV Cache 管理](part5-method-kv-cache.md)
- **返回目录**: [README.md](README.md)
