# Part 5: 方法 - KV Cache 管理 (Method: KV Cache Manager)

---

## 5.1 虚拟内存类比

### English (Original)

> **4.2 KV Cache Manager**
>
> The key idea behind vLLM's memory manager is analogous to the **virtual memory** in operating systems.

> OS partitions memory into **fixed-sized pages** and maps user programs' **logical pages** to **physical pages**.

> Contiguous logical pages can correspond to **non-contiguous physical memory pages**, allowing user programs to access memory as though it were contiguous.

> Moreover, **physical memory space needs not to be fully reserved in advance**, enabling the OS to **dynamically allocate physical pages as needed**.

### 中文翻译

> **4.2 KV Cache 管理器**
>
> vLLM 内存管理器背后的核心思想类似于操作系统中的**虚拟内存**。

> OS 将内存划分为**固定大小的页**，并将用户程序的**逻辑页**映射到**物理页**。

> 连续的逻辑页可以对应**非连续的物理内存页**，允许用户程序像访问连续内存一样访问内存。

> 此外，**物理内存空间不需要提前完全预留**，使 OS 能够**按需动态分配物理页**。

---

## 5.2 OS 与 vLLM 的对应关系

| OS 概念 | vLLM 对应 | 说明 |
|---------|-----------|------|
| 页 (Page) | KV 块 (KV Block) | 固定大小的内存单元 |
| 字节 (Byte) | Token | 数据的基本单位 |
| 进程 (Process) | 请求 (Request) | 独立的执行单元 |
| 页表 (Page Table) | 块表 (Block Table) | 逻辑到物理的映射 |
| 虚拟地址空间 | 逻辑 KV 块 | 顺序的抽象视图 |
| 物理内存 | 物理 KV 块 | 实际存储位置 |

---

## 5.3 块级内存管理

### English (Original)

> vLLM uses the ideas behind virtual memory to manage the KV cache in an LLM service. Enabled by PagedAttention, we organize the KV cache as **fixed-size KV blocks**, like pages in virtual memory.

> A request's KV cache is represented as a series of **logical KV blocks**, filled from left to right as new tokens and their KV cache are generated.

> The last KV block's unfilled positions are **reserved for future generations**.

### 中文翻译

> vLLM 使用虚拟内存背后的思想来管理 LLM 服务中的 KV cache。在 PagedAttention 的支持下，我们将 KV cache 组织为**固定大小的 KV 块**，就像虚拟内存中的页一样。

> 请求的 KV cache 表示为一系列**逻辑 KV 块**，随着新 token 及其 KV cache 的生成从左到右填充。

> 最后一个 KV 块的未填充位置**为未来的生成保留**。

---

## 5.4 物理块分配

### English (Original)

> On GPU workers, a **block engine** allocates a contiguous chunk of GPU DRAM and divides it into **physical KV blocks** (this is also done on CPU RAM for swapping; see §4.5).

> The **KV block manager** also maintains **block tables**—the mapping between logical and physical KV blocks of each request.

> Each block table entry records:
> 1. The corresponding **physical blocks** of a logical block
> 2. The **number of filled positions**

### 中文翻译

> 在 GPU 工作器上，**块引擎**分配一块连续的 GPU DRAM，并将其划分为**物理 KV 块**（这也用于 CPU RAM 上的交换；参见 §4.5）。

> **KV 块管理器**还维护**块表**——每个请求的逻辑和物理 KV 块之间的映射。

> 每个块表条目记录：
> 1. 逻辑块对应的**物理块**
> 2. **已填充位置的数量**

---

## 5.5 图 6 说明：块表转换

### Figure 6 描述

> **Figure 6: Block table translation in vLLM.**

**示例场景**：
- Prompt: "Four score and seven years ago our"
- 已生成: "fathers" → "brought" → ...

```
请求 A 的逻辑视图:
┌─────────┬─────────┬─────────┬─────────┐
│ Block 0 │ Block 1 │ Block 2 │ Block 3 │
│ (4 tokens)│(3 tokens)│(1 token)│ (空)   │
└─────────┴─────────┴─────────┴─────────┘
    ↓           ↓           ↓
    7           1           3
    ↓           ↓           ↓
物理 KV 块 (GPU DRAM):
┌─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┐
│  0  │  1  │  2  │  3  │  4  │  5  │  6  │  7  │  8  │
└─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┘

块表 (Block Table):
┌──────────────┬───────────────┬─────────┐
│ 逻辑块编号   │ 物理块编号    │ #filled │
├──────────────┼───────────────┼─────────┤
│     0        │      7        │    4    │
│     1        │      1        │    3    │
│     2        │      3        │    1    │
└──────────────┴───────────────┴─────────┘
```

**关键观察**：
- 逻辑块 0, 1, 2 映射到物理块 7, 1, 3（非连续）
- 每个条目记录已填充的 token 数量
- 块大小假设为 4

---

## 5.6 动态内存分配的优势

### English (Original)

> Separating logical and physical KV blocks allows vLLM to **dynamically grow the KV cache memory without reserving it for all positions in advance**, which **eliminates most memory waste** in existing systems, as in Fig. 2.

### 中文翻译

> 分离逻辑和物理 KV 块使 vLLM 能够**动态增长 KV cache 内存，而无需预先为所有位置保留**，这**消除了现有系统中的大部分内存浪费**，如图 2 所示。

---

## 5.7 解码过程示例

### English (Original)

> **4.3 Decoding with PagedAttention and vLLM**
>
> Next, we walk through an example, as in Fig. 6, to demonstrate how vLLM executes PagedAttention and manages the memory during the decoding process of a single input sequence:

### 中文翻译

> **4.3 使用 PagedAttention 和 vLLM 进行解码**
>
> 接下来，我们通过图 6 中的示例来演示 vLLM 如何执行 PagedAttention 并在单个输入序列的解码过程中管理内存：

---

## 5.8 步骤 1：Prompt 阶段

### English (Original)

> **①** As in OS's virtual memory, vLLM does not require reserving the memory for the maximum possible generated sequence length initially.

> Instead, it **reserves only the necessary KV blocks to accommodate the KV cache generated during prompt computation**.

> In this case, the prompt has 7 tokens, so vLLM maps the first 2 logical KV blocks (0 and 1) to 2 physical KV blocks (7 and 1, respectively).

> In the prefill step, vLLM generates the KV cache of the prompts and the first output token with a **conventional self-attention algorithm (e.g., FlashAttention [13])**.

> vLLM then stores the KV cache of the first 4 tokens in logical block 0 and the following 3 tokens in logical block 1. The remaining slot is reserved for the subsequent autoregressive generation phase.

### 中文翻译

> **①** 与 OS 的虚拟内存一样，vLLM 最初不需要为最大可能的生成序列长度保留内存。

> 相反，它**只保留必要的 KV 块来容纳 prompt 计算期间生成的 KV cache**。

> 在这种情况下，prompt 有 7 个 token，所以 vLLM 将前 2 个逻辑 KV 块（0 和 1）映射到 2 个物理 KV 块（分别是 7 和 1）。

> 在 prefill 步骤中，vLLM 使用**传统的 self-attention 算法（如 FlashAttention [13]）**生成 prompt 的 KV cache 和第一个输出 token。

> vLLM 然后将前 4 个 token 的 KV cache 存储在逻辑块 0 中，接下来的 3 个 token 存储在逻辑块 1 中。剩余的位置为后续的自回归生成阶段保留。

---

## 5.9 步骤 2：第一次自回归解码

### English (Original)

> **②** In the first autoregressive decoding step, vLLM generates the new token with the **PagedAttention algorithm** on physical blocks 7 and 1.

> Since one slot remains available in the last logical block, the newly generated KV cache is stored there, and the block table's **#filled record is updated**.

### 中文翻译

> **②** 在第一次自回归解码步骤中，vLLM 在物理块 7 和 1 上使用 **PagedAttention 算法**生成新 token。

> 由于最后一个逻辑块中还有一个位置可用，新生成的 KV cache 存储在那里，块表的 **#filled 记录被更新**。

---

## 5.10 步骤 3：分配新物理块

### English (Original)

> **③** At the second decoding step, as the last logical block is full, vLLM stores the newly generated KV cache in a new logical block; vLLM **allocates a new physical block** (physical block 3) for it and stores this mapping in the block table.

### 中文翻译

> **③** 在第二次解码步骤中，由于最后一个逻辑块已满，vLLM 将新生成的 KV cache 存储在新的逻辑块中；vLLM 为其**分配一个新的物理块**（物理块 3）并将此映射存储在块表中。

---

## 5.11 全局解码流程

### English (Original)

> Globally, for each decoding iteration, vLLM first **selects a set of candidate sequences for batching** (more in §4.5), and **allocates the physical blocks for the newly required logical blocks**.

> Then, vLLM **concatenates all the input tokens of the current iteration** (i.e., all tokens for prompt phase requests and the latest tokens for generation phase requests) **as one sequence and feeds it into the LLM**.

> During LLM's computation, vLLM uses the **PagedAttention kernel to access the previous KV cache stored in the form of logical KV blocks** and **saves the newly generated KV cache into the physical KV blocks**.
>Storing multiple tokens within a KV block (blocksize > 1) enables the PagedAttention kernel to process the KV cache across more positions in parallel, thus increasing the hardware utilization and reducing latency.
>However, a larger block size also increases memory fragmentation. We study the effect of block size in §7.2.

### 中文翻译

> 全局而言，对于每次解码迭代，vLLM 首先为批处理**选择一组候选序列**（详见 §4.5），并**为新需要的逻辑块分配物理块**。

> 然后，vLLM **连接当前迭代的所有输入 token**（即 prompt 阶段请求的所有 token 和生成阶段请求的最新 token）**作为一个序列并将其输入 LLM**。

> 在 LLM 计算过程中，vLLM 使用 **PagedAttention 内核访问以逻辑 KV 块形式存储的先前 KV cache**，并**将新生成的 KV cache 保存到物理 KV 块中**。

> 在一个 KV 块中存储多个 token（块大小 > 1）使 PagedAttention 算子能够并行处理更多位置的 KV 缓存，从而提高硬件利用率并降低延迟。

> 然而，较大的块大小也会增加内存碎片。我们在 §7.2 中研究了块大小的影响。
---

## 5.12 内存效率

### English (Original)

> Again, vLLM **dynamically assigns new physical blocks to logical blocks** as more tokens and their KV cache are generated.

> As all the blocks are filled from left to right and a new physical block is only allocated when all previous blocks are full, **vLLM limits all the memory wastes for a request within one block**, so it can **effectively utilize all the memory**, as shown in Fig. 2.

> This allows **more requests to fit into memory for batching**—hence improving the throughput.

### 中文翻译

> 此外，vLLM 随着更多 token 及其 KV cache 的生成**动态地将新物理块分配给逻辑块**。

> 由于所有块都从左到右填充，并且只有当所有先前的块都满时才分配新的物理块，**vLLM 将请求的所有内存浪费限制在一个块内**，因此可以**有效利用所有内存**，如图 2 所示。

> 这允许**更多请求适应内存进行批处理**——从而提高吞吐量。

---

## 5.13 图 7 说明：多请求内存管理

### Figure 7 描述

> **Figure 7: Storing the KV cache of two requests at the same time in vLLM.**

### English (Original)

> In Fig. 7, we show an example of vLLM managing the memory for two sequences.

> The logical blocks of the two sequences are **mapped to different physical blocks within the space reserved by the block engine in GPU workers**.

> The neighboring logical blocks of both sequences **do not need to be contiguous in physical GPU memory** and the space of physical blocks can be **effectively utilized by both sequences**.

### 中文翻译

> 在图 7 中，我们展示了 vLLM 管理两个序列内存的示例。

> 两个序列的逻辑块**映射到 GPU 工作器中块引擎保留的空间内的不同物理块**。

> 两个序列的相邻逻辑块**不需要在物理 GPU 内存中连续**，物理块的空间可以被两个序列**有效利用**。

**示意图**：
```
请求 A:
逻辑块: [Block 0] [Block 1] [Block 2]
         ↓         ↓         ↓
物理块:   7         1         3

请求 B:
逻辑块: [Block 0] [Block 1] [Block 2]
         ↓         ↓         ↓
物理块:   2         5         6

物理 KV 块 (GPU DRAM):
┌─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┐
│  0  │  1  │  2  │  3  │  4  │  5  │  6  │  7  │  8  │
│     │ A-1 │ B-0 │ A-2 │     │ B-1 │ B-2 │ A-0 │     │
└─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┘
```

**关键观察**：
- 两个请求的逻辑块映射到不同的物理块
- 相邻的逻辑块不需要在物理内存中连续
- 物理块空间可以被两个序列有效利用

---

## 导航

- **上一部分**: [Part 4 - 方法：PagedAttention](part4-method-pagedattention.md)
- **下一部分**: [Part 6 - 方法：解码与调度](part6-method-decoding.md)
- **返回目录**: [README.md](README.md)
