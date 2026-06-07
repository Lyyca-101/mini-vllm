# Part 6: 方法 - 解码与调度 (Method: Decoding and Scheduling)

---

## 6.1 其他解码场景

### English (Original)

> **4.4 Application to Other Decoding Scenarios**
>
> §4.3 shows how PagedAttention and vLLM handle basic decoding algorithms, such as greedy decoding and sampling, that take one user prompt as input and generate a single output sequence.

> In many successful LLM applications, an LLM service must offer **more complex decoding scenarios** that exhibit complex accessing patterns and more opportunities for memory sharing.

### 中文翻译

> **4.4 应用于其他解码场景**
>
> §4.3 展示了 PagedAttention 和 vLLM 如何处理基本解码算法，如贪婪解码和采样，这些算法以一个用户 prompt 作为输入并生成单个输出序列。

> 在许多成功的 LLM 应用中，LLM 服务必须提供**更复杂的解码场景**，这些场景表现出复杂的访问模式和更多的内存共享机会。

---

## 6.2 并行采样 (Parallel Sampling)

### English (Original)

> **Parallel sampling.** In LLM-based program assistants, an LLM generates **multiple sampled outputs** for a single input prompt; users can choose a favorite output from various candidates.

> **So far we have implicitly assumed that a request generates a single sequence. In the remainder of this paper, we assume the more general case in which a request generates multiple sequences.**

> In parallel sampling, one request includes multiple samples sharing the same input prompt, allowing the **KV cache of the prompt to be shared** as well.

> Via its PagedAttention and paged memory management, **vLLM can realize this sharing easily and save memory**.

### 中文翻译

> **并行采样。** 在基于 LLM 的编程助手中，LLM 为单个输入 prompt 生成**多个采样输出**；用户可以从各种候选中选择一个喜欢的输出。

> **到目前为止，我们隐含假设一个请求生成单个序列。在本文的其余部分，我们假设更一般的情况，即一个请求生成多个序列。**

> 在并行采样中，一个请求包括多个共享相同输入 prompt 的采样，从而允许**共享 prompt 的 KV cache**。

> 通过其 PagedAttention 和分页内存管理，**vLLM 可以轻松实现这种共享并节省内存**。

---

## 6.3 图 8 说明：并行采样示例

### Figure 8 描述

> **Figure 8: Parallel sampling example.**

### English (Original)

> Fig. 8 shows an example of parallel decoding for two outputs. Since both outputs share the same prompt, we only reserve space for **one copy of the prompt's state at the prompt phase**; the logical blocks for the prompts of both sequences are **mapped to the same physical blocks**: the logical block 0 and 1 of both sequences are mapped to physical blocks 7 and 1, respectively.

> Since a single physical block can be mapped to multiple logical blocks, we introduce a **reference count** for each physical block. In this case, the reference counts for physical blocks 7 and 1 are both 2.

> At the generation phase, the two outputs sample different output tokens and need separate storage for KV cache. vLLM implements a **copy-on-write mechanism** at the block granularity for the physical blocks that need modification by multiple sequences, similar to the copy-on-write technique in OS virtual memory (e.g., when forking a process).

### 中文翻译

> 图 8 展示了两个输出的并行解码示例。由于两个输出共享相同的 prompt，我们在 prompt 阶段只为 **prompt 状态的一份副本保留空间**；两个序列的 prompt 逻辑块**映射到相同的物理块**：两个序列的逻辑块 0 和 1 分别映射到物理块 7 和 1。

> 由于单个物理块可以映射到多个逻辑块，我们为每个物理块引入**引用计数**。在这种情况下，物理块 7 和 1 的引用计数都是 2。

> 在生成阶段，两个输出采样不同的输出 token，需要单独的存储空间来存储 KV cache。vLLM 在块粒度上为需要被多个序列修改的物理块实现**写时复制机制**，类似于 OS 虚拟内存中的写时复制技术（例如，fork 进程时）。

**示意图**：
```
Sample A1:
逻辑块: [Block 0] [Block 1]
         ↓         ↓
物理块:   7         1 → 3 (Copy-on-Write)
         │         │
         │    ┌────┘
         │    ↓
Sample A2:      [Block 0] [Block 1]
逻辑块:          ↓         ↓
物理块:          7         1

引用计数变化:
物理块 7: Ref count = 2 (共享)
物理块 1: Ref count = 2 → 1 → 新分配物理块 3
```

**写时复制 (Copy-on-Write) 机制详细过程**：

### English (Original)

> Specifically, in Fig. 8, when sample A1 needs to write to its last logical block (logical block 1), vLLM recognizes that the reference count of the corresponding physical block (physical block 1) is greater than 1; it allocates a new physical block (physical block 3), instructs the block engine to copy the information from physical block 1, and decreases the reference count to 1.

> Next, when sample A2 writes to physical block 1, the reference count is already reduced to 1; thus A2 directly writes its newly generated KV cache to physical block 1.

### 中文翻译

> 具体来说，在图 8 中，当 sample A1 需要写入其最后一个逻辑块（逻辑块 1）时，vLLM 识别出相应物理块（物理块 1）的引用计数大于 1；它分配一个新的物理块（物理块 3），指示块引擎从物理块 1 复制信息，并将引用计数减少到 1。

> 接下来，当 sample A2 写入物理块 1 时，引用计数已经减少到 1；因此 A2 直接将其新生成的 KV cache 写入物理块 1。

---

## 6.4 并行采样的内存节省

### English (Original)

> In summary, vLLM enables the sharing of most of the space used to store the prompts' KV cache across multiple output samples, with the exception of the final logical block, which is managed by a copy-on-write mechanism.

> By sharing physical blocks across multiple samples, **memory usage can be greatly reduced, especially for long input prompts**.

### 中文翻译

> 总之，vLLM 允许在多个输出采样之间共享用于存储 prompt KV cache 的大部分空间，除了最后一个逻辑块，它由写时复制机制管理。

> 通过在多个采样之间共享物理块，**可以大大减少内存使用，特别是对于长输入 prompt**。

---

## 6.5 束搜索 (Beam Search)

### English (Original)

> **Beam search.** In LLM tasks like machine translation, the users expect the **top-k most appropriate translations** output by the LLM.

> Beam search is widely used to decode the most probable output sequence from an LLM, as it mitigates the computational complexity of fully traversing the sample space.

> The algorithm relies on the **beam width parameter k**, which determines the number of top candidates retained at every step.

> **During decoding, beam search expands each candidate sequence in the beam by considering all possible tokens, computes their respective probabilities using the LLM, and retains the top-k most probable sequences out of k·|V| candidates, where |V| is the vocabulary size.**

### 中文翻译

> **束搜索。** 在机器翻译等 LLM 任务中，用户期望 LLM 输出**最合适的前 k 个翻译**。

> 束搜索广泛用于从 LLM 解码最可能的输出序列，因为它减轻了完全遍历样本空间的计算复杂性。

> 该算法依赖于**束宽度参数 k**，它决定了每一步保留的顶级候选数量。

> **在解码过程中，束搜索通过考虑所有可能的 token 来扩展 beam 中的每个候选序列，使用 LLM 计算它们各自的概率，并从 k·|V| 个候选中保留前 k 个最可能的序列，其中 |V| 是词汇表大小。**

---

## 6.6 图 9 说明：束搜索示例

### Figure 9 描述

> **Figure 9: Beam search example.**

### English (Original)

> Unlike parallel decoding, beam search facilities sharing **not only the initial prompt blocks but also other blocks across different candidates**, and the sharing patterns **dynamically change** as the decoding process advances, similar to the process tree in the OS created by compound forks.

> Fig. 9 shows how vLLM manages the KV blocks for a beam search example with k=4.

> **Prior to the iteration illustrated as the dotted line**, each candidate sequence has used 4 full logical blocks.

> All beam candidates **share the first block 0 (i.e., prompt)**. Candidate 3 **digresses from others from the second block**. Candidates 0-2 **share the first 3 blocks and diverge at the fourth block**.

> **At subsequent iterations**, the top-4 probable candidates all **originate from candidates 1 and 2**.

### 中文翻译

> 与并行解码不同，束搜索不仅支持共享**初始 prompt 块，还支持跨不同候选共享其他块**，并且共享模式随着解码过程的推进**动态变化**，类似于 OS 中通过复合 fork 创建的进程树。

> 图 9 展示了 vLLM 如何管理 k=4 的束搜索示例的 KV 块。

> **在虚线所示的迭代之前**，每个候选序列已使用了 4 个完整的逻辑块。

> 所有束候选**共享第一个块 0（即 prompt）**。候选 3 **从第二个块开始与其他候选分叉**。候选 0-2 **共享前 3 个块，在第四个块处分叉**。

> **在后续迭代中**，前 4 个可能的候选都**源自候选 1 和 2**。

**示意图**：
```
迭代前（虚线之前）:
Candidate 0: Block 0 → Block 1 → Block 2 → Block 6
Candidate 1: Block 0 → Block 1 → Block 3 → Block 7
Candidate 2: Block 0 → Block 1 → Block 3 → Block 8
Candidate 3: Block 0 → Block 4 → Block 5

迭代后（新候选）:
Candidate 0: Block 0 → Block 1 → Block 3 → Block 7 → Block 9
Candidate 1: Block 0 → Block 1 → Block 3 → Block 7 → Block 10
Candidate 2: Block 0 → Block 1 → Block 3 → Block 6 → Block 11
Candidate 3: Block 0 → Block 1 → Block 3 → Block 6 → Block 12

释放的块: 2, 4, 5, 8 (引用计数变为 0)
新分配的块: 9, 10, 11, 12
```

**共享模式分析**：
- 所有候选共享 Block 0（prompt）
- Candidate 3 从第二个块开始分叉
- Candidates 0-2 共享前 3 个块，在第四个块分叉
- 新候选来自 Candidates 1 和 2

---

## 6.7 束搜索的动态共享

### English (Original)

> As the original candidates 0 and 3 are no longer among the top candidates:
> - Their logical blocks are **freed**
> - The reference counts of corresponding physical blocks are **reduced**
> - vLLM **frees all physical blocks whose reference counts reach 0**

### 中文翻译

> 当原始候选 0 和 3 不再是顶级候选时：
> - 它们的逻辑块被**释放**
> - 相应物理块的引用计数被**减少**
> - vLLM **释放所有引用计数达到 0 的物理块**（块 2, 4, 5, 8）

> 然后，vLLM 分配新的物理块（块 9-12）来存储来自新候选的新 KV cache。现在，所有候选共享块 0, 1, 3；候选 0 和 1 共享块 6，候选 2 和 3 进一步共享块 7。

---

## 6.8 束搜索的性能优势

### English (Original)

> Previous LLM serving systems require **frequent memory copies** of the KV cache across the beam candidates.

> **For example, in the case shown in Fig. 9, after the dotted line, candidate 3 would need to copy a large portion of candidate 2's KV cache to continue generation.**

> **This frequent memory copy overhead is significantly reduced by vLLM's physical block sharing.**

> In vLLM, **most blocks of different beam candidates can be shared**.

> The copy-on-write mechanism is applied only when the newly generated tokens are within an old shared block, as in parallel decoding. **This involves only copying one block of data**.

### 中文翻译

> 以前的 LLM 服务系统需要跨束候选**频繁复制 KV cache 内存**。

> **例如，在图 9 所示的情况下，虚线之后，候选 3 需要复制候选 2 的 KV cache 的大部分才能继续生成。**

> **这种频繁的内存复制开销通过 vLLM 的物理块共享显著减少。**

> 在 vLLM 中，**不同束候选的大多数块都可以共享**。

> 写时复制机制仅在新生成的 token 位于旧共享块内时应用，如并行解码。**这只涉及复制一个块的数据**。

---

## 6.9 共享前缀 (Shared Prefix)

### English (Original)

> **Shared prefix.** Commonly, the LLM user provides a (long) description of the task including instructions and example inputs and outputs, also known as **system prompt**.

> The description is concatenated with the actual task input to form the prompt of the request. The LLM generates outputs based on the full prompt. Fig. 10 shows an example.

> **Moreover, the shared prefix can be further tuned, via prompt engineering, to improve the accuracy of the downstream tasks.**

> For this type of application, many user prompts **share a prefix**, thus the LLM service provider can **store the KV cache of the prefix in advance** to reduce the redundant computation spent on the prefix.

### 中文翻译

> **共享前缀。** 通常，LLM 用户提供任务的（长）描述，包括指令和示例输入和输出，也称为**系统 prompt**。

> 该描述与实际任务输入连接形成请求的 prompt。LLM 基于完整的 prompt 生成输出。图 10 展示了一个示例。

> **此外，可以通过 prompt 工程进一步调整共享前缀，以提高下游任务的准确性。**

> 对于这种类型的应用，许多用户 prompt **共享一个前缀**，因此 LLM 服务提供商可以**提前存储前缀的 KV cache** 以减少在前缀上花费的冗余计算。

---

## 6.10 图 10 说明：共享前缀示例

### Figure 10 描述

> **Figure 10: Shared prompt example for machine translation.**

```
序列 A 的 Prompt:
┌─────────────────────────────────────────┬──────────┐
│         Shared Prefix                   │ Task input│
│ "Translate English to French:           │ "cheese"  │
│  'sea otter' => 'loutre de mer'         │           │
│  'peppermint' => 'menthe poivrée'       │           │
│  'plush girafe' => 'girafe en peluche'" │           │
└─────────────────────────────────────────┴──────────┘
                    ↓
序列 A LLM output: "fromage"

序列 B 的 Prompt:
┌─────────────────────────────────────────┬──────────┐
│         Shared Prefix                   │ Task input│
│ "Translate English to French:           │ "I love   │
│  'sea otter' => 'loutre de mer'         │  you"     │
│  'peppermint' => 'menthe poivrée'       │           │
│  'plush girafe' => 'girafe en peluche'" │           │
└─────────────────────────────────────────┴──────────┘
                    ↓
序列 B LLM output: "Je t'aime"
```

**关键特点**：
- 共享前缀可以是多示例（few-shot）的指令和示例
- 只有任务输入部分需要重新计算
- 可以通过 prompt 工程优化下游任务准确性

---

## 6.11 共享前缀的实现

### English (Original)

> In vLLM, this can be conveniently achieved by **reserving a set of physical blocks for a set of predefined shared prefixes** by the LLM service provider, as how OS handles shared library across processes.

> A user input prompt with the shared prefix can simply **map its logical blocks to the cached physical blocks** (with the last block marked copy-on-write).

> The prompt phase computation only needs to execute on the **user's task input**.

### 中文翻译

> 在 vLLM 中，这可以通过 LLM 服务提供商**为一组预定义的共享前缀保留一组物理块**来方便地实现，就像 OS 处理跨进程的共享库一样。

> 带有共享前缀的用户输入 prompt 可以简单地**将其逻辑块映射到缓存的物理块**（最后一个块标记为写时复制）。

> prompt 阶段计算只需要在**用户的任务输入**上执行。

---

## 6.12 混合解码方法

### English (Original)

> **Mixed decoding methods.** The decoding methods discussed earlier exhibit diverse memory sharing and accessing patterns.

> Nonetheless, vLLM facilitates the **simultaneous processing of requests with different decoding preferences**, which existing systems **cannot efficiently do**.

> This is because vLLM **conceals the complex memory sharing between different sequences** via a common mapping layer that translates logical blocks to physical blocks.

> The LLM and its execution kernel only see a list of physical block IDs for each sequence and **do not need to handle sharing patterns across sequences**.

> **Compared to existing systems, this approach broadens the batching opportunities for requests with different sampling requirements, ultimately increasing the system's overall throughput.**

### 中文翻译

> **混合解码方法。** 前面讨论的解码方法表现出不同的内存共享和访问模式。

> 尽管如此，vLLM 促进了**具有不同解码偏好的请求的同时处理**，这是现有系统**无法高效做到的**。

> 这是因为 vLLM 通过将逻辑块转换为物理块的公共映射层**隐藏了不同序列之间复杂的内存共享**。

> LLM 及其执行内核只看到每个序列的物理块 ID 列表，**不需要处理跨序列的共享模式**。

> **与现有系统相比，这种方法扩大了具有不同采样要求的请求的批处理机会，最终提高了系统的整体吞吐量。**

---

## 6.13 调度与抢占

### English (Original)

> **4.5 Scheduling and Preemption**
>
> When the request traffic surpasses the system's capacity, vLLM must **prioritize a subset of requests**.

> In vLLM, we adopt the **first-come-first-serve (FCFS) scheduling policy** for all requests, ensuring fairness and preventing starvation.

> When vLLM needs to preempt requests, it ensures that the **earliest arrived requests are served first** and the **latest requests are preempted first**.

### 中文翻译

> **4.5 调度与抢占**
>
> 当请求流量超过系统容量时，vLLM 必须**优先处理一部分请求**。

> 在 vLLM 中，我们对所有请求采用**先来先服务 (FCFS) 调度策略**，确保公平性并防止饥饿。

> 当 vLLM 需要抢占请求时，它确保**最早到达的请求首先被服务**，**最新的请求首先被抢占**。

---

## 6.14 LLM 服务的独特挑战

### English (Original)

> LLM services face a unique challenge: the input prompts for an LLM can vary significantly in length, and the resulting output lengths are **not known a priori**, contingent on both the input prompt and the model.

> As the number of requests and their outputs grow, vLLM can **run out of the GPU's physical blocks** to store the newly generated KV cache.

> There are **two classic questions** that vLLM needs to answer **in this context**:
> 1. **(1) Which blocks should it evict?**
> 2. **(2) How to recover evicted blocks if needed again?**

> Typically, eviction policies use heuristics to predict which block will be accessed furthest in the future and evict that block.

### 中文翻译

> LLM 服务面临一个独特的挑战：LLM 的输入 prompt 长度可能差异很大，而结果输出长度**不是预先知道的**，取决于输入 prompt 和模型。

> 随着请求数量及其输出的增长，vLLM 可能**耗尽 GPU 的物理块**来存储新生成的 KV cache。

> 在这种情况下，vLLM 需要回答**两个经典问题**：
> 1. **(1) 应该驱逐哪些块？**
> 2. **(2) 如果再次需要，如何恢复被驱逐的块？**

> 通常，驱逐策略使用启发式方法来预测哪个块将在未来最远被访问，并驱逐该块。

---

## 6.15 驱逐策略

### English (Original)

> Since in our case we know that **all blocks of a sequence are accessed together**, we implement an **all-or-nothing eviction policy**, i.e., either evict all or none of the blocks of a sequence.

> Furthermore, multiple sequences within one request (e.g., beam candidates in one beam search request) are **gang-scheduled** as a **sequence group**.

> The sequences within one sequence group are **always preempted or rescheduled together** due to potential memory sharing across those sequences.

### 中文翻译

> 由于在我们的情况下，我们知道**一个序列的所有块是一起被访问的**，我们实现了**全有或全无的驱逐策略**，即要么驱逐一个序列的所有块，要么不驱逐任何块。

> 此外，一个请求中的多个序列（例如，一个束搜索请求中的束候选）作为**序列组**被**联合调度**。

> 一个序列组内的序列由于潜在的内存共享，**总是一起被抢占或重新调度**。

---

## 6.16 恢复技术概述

### English (Original)

> To answer the second question of **how to recover an evicted block**, we consider **two techniques**:

### 中文翻译

> 为了回答**如何恢复被驱逐的块**这第二个问题，我们考虑**两种技术**：

---

## 6.17 恢复技术：交换

### English (Original)

> **Swapping.** This is the classic technique used by most virtual memory implementations which copy the evicted pages to a swap space on the disk.

> In our case, we copy evicted blocks to the **CPU memory**.

> As shown in Fig. 4, besides the GPU block allocator, vLLM includes a **CPU block allocator** to manage the physical blocks swapped to CPU RAM.

> When vLLM exhausts free physical blocks for new tokens:
> 1. It **selects a set of sequences to evict** and transfer their KV cache to the CPU
> 2. Once it preempts a sequence and evicts its blocks, vLLM **stops accepting new requests** until all preempted sequences are completed
> 3. Once a request completes, its blocks are **freed from memory**, and the blocks of a preempted sequence are **brought back in** to continue the processing

> Note that with this design, the number of blocks swapped to the CPU RAM **never exceeds the number of total physical blocks in the GPU RAM**, so the swap space on the CPU RAM is **bounded by the GPU memory** allocated for the KV cache.

### 中文翻译

> **交换。** 这是大多数虚拟内存实现使用的经典技术，将被驱逐的页复制到磁盘上的交换空间。

> 在我们的情况下，我们将被驱逐的块复制到 **CPU 内存**。

> 如图 4 所示，除了 GPU 块分配器外，vLLM 还包括一个 **CPU 块分配器**来管理换出到 CPU RAM 的物理块。

> 当 vLLM 耗尽用于新 token 的空闲物理块时：
> 1. 它**选择一组要驱逐的序列**并将它们的 KV cache 传输到 CPU
> 2. 一旦它抢占一个序列并驱逐其块，vLLM **停止接受新请求**，直到所有被抢占的序列完成
> 3. 一旦请求完成，其块从内存中**释放**，被抢占序列的块被**带回**以继续处理

> 注意，通过这种设计，换出到 CPU RAM 的块数量**永远不会超过 GPU RAM 中总物理块的数量**，因此 CPU RAM 上的交换空间**受限于为 KV cache 分配的 GPU 内存**。

---

## 6.18 恢复技术：重计算

### English (Original)

> **Recomputation.** In this case, we simply **recompute the KV cache** when the preempted sequences are rescheduled.

> Note that recomputation latency can be **significantly lower than the original latency**, as the tokens generated at decoding can be concatenated with the original user prompt as a new prompt—their KV cache at all positions can be generated in **one prompt phase iteration**.

### 中文翻译

> **重计算。** 在这种情况下，我们只是在被抢占的序列被重新调度时**重新计算 KV cache**。

> 注意，重计算延迟可能**显著低于原始延迟**，因为在解码时生成的 token 可以与原始用户 prompt 连接作为新 prompt——它们在所有位置的 KV cache 可以在**一次 prompt 阶段迭代**中生成。

---

## 6.19 交换 vs 重计算对比

| 特性 | 交换 (Swapping) | 重计算 (Recomputation) |
|------|-----------------|------------------------|
| **依赖** | PCIe 带宽 | GPU 计算能力 |
| **小块大小** | 开销高（多次小传输） | 效率高 |
| **大块大小** | 效率高 | 效率相对低 |
| **CPU 内存需求** | 需要 | 不需要 |
| **实现复杂度** | 较高 | 较低 |

---

## 6.20 性能权衡说明

### English (Original)

> The performances of swapping and recomputation depend on the bandwidth between CPU RAM and GPU memory and the computation power of the GPU. We examine the speeds of swapping and recomputation in §7.3.

### 中文翻译

> 交换和重计算的性能取决于 CPU RAM 和 GPU 内存之间的带宽以及 GPU 的计算能力。我们在 §7.3 中研究了交换和重计算的速度。

---

## 6.21 分布式执行

### English (Original)

> **4.6 Distributed Execution**
>
> Many LLMs have parameter sizes exceeding the capacity of a single GPU. Therefore, it is necessary to partition them across distributed GPUs and execute them in a model parallel fashion.

### 中文翻译

> **4.6 分布式执行**
>
> 许多 LLM 的参数大小超过了单个 GPU 的容量。因此，有必要将它们跨分布式 GPU 分区并以模型并行方式执行。

---

## 6.22 模型并行策略

### English (Original)

> This calls for a memory manager capable of handling distributed memory. vLLM is effective in distributed settings by supporting the widely used **Megatron-LM style tensor model parallelism strategy** on Transformers.

> This strategy adheres to an **SPMD (Single Program Multiple Data) execution schedule**, wherein the linear layers are partitioned to perform block-wise matrix multiplication, and the GPUs constantly synchronize intermediate results via an **all-reduce operation**.

> Specifically, the attention operator is split on the **attention head dimension**, each SPMD process takes care of a subset of attention heads in multi-head attention.

### 中文翻译

> 这需要一个能够处理分布式内存的内存管理器。vLLM 通过支持广泛使用的 **Megatron-LM 风格张量模型并行策略**在分布式环境中有效运行。

> 该策略遵循 **SPMD（单程序多数据）执行调度**，其中线性层被分区以执行块级矩阵乘法，GPU 通过 **all-reduce 操作**不断同步中间结果。

> 具体来说，注意力算子在**注意力头维度**上分割，每个 SPMD 进程负责多头注意力中的一部分注意力头。

---

## 6.23 分布式环境下的 KV Cache 管理

### English (Original)

> We observe that even with model parallel execution, each model shard still **processes the same set of input tokens**, thus **requiring the KV Cache for the same positions**.

> Therefore, vLLM features a **single KV cache manager within the centralized scheduler**, as in Fig. 4. Different GPU workers share the manager, as well as the mapping from logical blocks to physical blocks.

> This common mapping allows GPU workers to execute the model with the physical blocks provided by the scheduler for each input request. Although each GPU worker has the same physical block IDs, a worker only stores **a portion of the KV cache for its corresponding attention heads**.

### 中文翻译

> 我们观察到，即使使用模型并行执行，每个模型分片仍然**处理相同的输入 token 集合**，因此**需要相同位置的 KV Cache**。

> 因此，vLLM 在集中式调度器中具有**单个 KV cache 管理器**，如图 4 所示。不同的 GPU 工作器共享该管理器，以及从逻辑块到物理块的映射。

> 这种公共映射允许 GPU 工作器使用调度器为每个输入请求提供的物理块来执行模型。虽然每个 GPU 工作器具有相同的物理块 ID，但工作器只存储**其对应注意力头的一部分 KV cache**。

---

## 6.24 分布式执行流程

### English (Original)

> In each step, the scheduler first prepares the message with **input token IDs for each request in the batch**, as well as the **block table for each request**.

> Next, the scheduler **broadcasts this control message to the GPU workers**. Then, the GPU workers start to execute the model with the input token IDs.

> In the attention layers, the GPU workers **read the KV cache according to the block table** in the control message.

> During execution, the GPU workers synchronize the intermediate results with the **all-reduce communication primitive without the coordination of the scheduler**.

> In the end, the GPU workers send the **sampled tokens of this iteration back to the scheduler**.

### 中文翻译

> 在每一步中，调度器首先准备包含**批处理中每个请求的输入 token ID**以及**每个请求的块表**的消息。

> 接下来，调度器**将此控制消息广播给 GPU 工作器**。然后，GPU 工作器开始使用输入 token ID 执行模型。

> 在注意力层中，GPU 工作器**根据控制消息中的块表读取 KV cache**。

> 在执行过程中，GPU 工作器使用 **all-reduce 通信原语同步中间结果，无需调度器协调**。

> 最后，GPU 工作器将**本次迭代采样的 token 发送回调度器**。

---

## 6.25 分布式设计总结

### English (Original)

> In summary, GPU workers do not need to synchronize on memory management as they only need to **receive all the memory management information at the beginning of each decoding iteration along with the step inputs**.

### 中文翻译

> 总之，GPU 工作器不需要在内存管理上同步，因为它们只需要**在每个解码迭代开始时连同步骤输入一起接收所有内存管理信息**。

---

## 导航

- **上一部分**: [Part 5 - 方法：KV Cache 管理](part5-method-kv-cache.md)
- **下一部分**: [Part 7 - 实现](part7-implementation.md)
- **返回目录**: [README.md](README.md)
