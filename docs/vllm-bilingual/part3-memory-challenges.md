# Part 3: LLM 服务中的内存挑战 (Memory Challenges in LLM Serving)

---

## 3.1 内存瓶颈概述

### English (Original)

> Although fine-grained batching reduces the waste of computing and enables requests to be batched in a more flexible way, **the number of requests that can be batched together is still constrained by GPU memory capacity**, particularly the space allocated to store the KV cache.

> In other words, **the serving system's throughput is memory-bound**.

> Overcoming this memory-bound requires addressing the following challenges in the memory management:

### 中文翻译

> 尽管细粒度批处理减少了计算浪费并使请求能够以更灵活的方式批处理，但**可以批处理在一起的请求数量仍然受到 GPU 内存容量的限制**，特别是分配给存储 KV cache 的空间。

> 换句话说，**服务系统的吞吐量是内存受限的**。

> 克服这个内存瓶颈需要解决内存管理中的以下挑战：

---

## 3.2 挑战一：大型 KV Cache

### English (Original)

> **Large KV cache.** The KV Cache size grows quickly with the number of requests.

> As an example, for the **13B parameter OPT model**:
> - The KV cache of a single token demands **800 KB** of space
> - Calculated as: $2 \times 5120 \times 40 \times 2 = 800$ KB
>   - 2 (key and value vectors)
>   - 5120 (hidden state size)
>   - 40 (number of layers)
>   - 2 (bytes per FP16)

> Since OPT can generate sequences up to 2048 tokens, the memory required to store the KV cache of one request can be as much as **1.6 GB**.

> Concurrent GPUs have memory capacities in the tens of GBs. Even if all available memory was allocated to KV cache, **only a few tens of requests could be accommodated**.

### 中文翻译

> **大型 KV cache。** KV cache 大小随请求数量快速增长。

> 以 **130 亿参数的 OPT 模型**为例：
> - 单个 token 的 KV cache 需要 **800 KB** 空间
> - 计算公式：2 × 5120 × 40 × 2 = 800 KB
>   - 2（键和值向量）
>   - 5120（隐藏状态大小）
>   - 40（层数）
>   - 2（FP16 字节数）

> 由于 OPT 可以生成最多 2048 个 token 的序列，存储一个请求的 KV cache 所需的内存可能高达 **1.6 GB**。

> 当前的 GPU 内存容量为数十 GB。即使将所有可用内存分配给 KV cache，**也只能容纳几十个请求**。

---

## 3.3 GPU 计算与内存增长趋势

### English (Original)

> Moreover, inefficient memory management can further decrease the batch size, as shown in Fig. 2.

> Additionally, given the current trends, **the GPU's computation speed grows faster than the memory capacity**.

> For example, from NVIDIA A100 to H100:
> - The FLOPS increases by **more than 2×**
> - But the GPU memory stays at **80GB maximum**

> Therefore, we believe **the memory will become an increasingly significant bottleneck**.

### 中文翻译

> 此外，低效的内存管理会进一步减少批量大小，如图 2 所示。

> 此外，鉴于当前趋势，**GPU 的计算速度增长快于内存容量**。

> 例如，从 NVIDIA A100 到 H100：
> - FLOPS 增加了 **2 倍以上**
> - 但 GPU 内存保持在 **80GB 最大值**

> 因此，我们认为**内存将成为越来越重要的瓶颈**。

---

## 3.4 挑战二：复杂的解码算法

### English (Original)

> **Complex decoding algorithms.** LLM services offer a range of decoding algorithms for users to select from, each with varying implications for memory management complexity.

### 并行采样 (Parallel Sampling)

> For example, when users request multiple random samples from a single input prompt (a typical use case in program suggestion):
> - The KV cache of the prompt part, which accounts for **12% of the total KV cache memory** in our experiment, can be **shared** to minimize memory usage.
> - On the other hand, the KV cache during the autoregressive generation phase should **remain unshared** due to the different sample results and their dependence on context and position.

### 束搜索 (Beam Search)

> In more sophisticated algorithms like beam search:
> - Different request beams can share **larger portions** (up to **55% memory saving**) of their KV cache
> - The sharing pattern **evolves** as the decoding process advances

### 中文翻译

> **复杂的解码算法。** LLM 服务为用户提供了一系列解码算法可供选择，每种算法对内存管理复杂性有不同的影响。

### 并行采样

> 例如，当用户从单个输入 prompt 请求多个随机采样时（程序建议中的典型用例）：
> - prompt 部分的 KV cache 占我们实验中总 KV cache 内存的 **12%**，可以**共享**以最小化内存使用。
> - 另一方面，自回归生成阶段的 KV cache 应**保持不共享**，因为不同的采样结果及其对上下文和位置的依赖。

### 束搜索

> 在更复杂的算法如束搜索中：
> - 不同的请求束可以共享其 KV cache 的**更大部分**（高达 **55% 内存节省**）
> - 共享模式随着解码过程的推进而**演变**

---

## 3.5 挑战三：未知输入输出长度的调度

### English (Original)

> **Scheduling for unknown input & output lengths.** The requests to an LLM service exhibit variability in their input and output lengths.

> This requires the memory management system to:
> 1. **Accommodate a wide range of prompt lengths**
> 2. Handle expanding memory requirements as the output length of a request grows at decoding
> 3. Make scheduling decisions when memory may be exhausted, such as **deleting or swapping out** the KV cache of some requests from GPU memory

### 中文翻译

> **未知输入输出长度的调度。** 对 LLM 服务的请求在输入和输出长度上表现出可变性。

> 这要求内存管理系统：
> 1. **适应各种 prompt 长度**
> 2. 处理请求输出长度在解码时增长导致的内存需求扩展
> 3. 在内存可能耗尽时做出调度决策，例如从 GPU 内存中**删除或换出**某些请求的 KV cache

---

## 3.6 现有系统的内存管理

### English (Original)

> **3.1 Memory Management in Existing Systems**
>
> Since most operators in current deep learning frameworks require tensors to be stored in contiguous memory, previous LLM serving systems also store the KV cache of one request as a **contiguous tensor** across the different positions.

> Due to the unpredictable output lengths from the LLM, they **statically allocate a chunk of memory** for a request based on the request's **maximum possible sequence length**, irrespective of the actual input or eventual output length of the request.

### 中文翻译

> **3.1 现有系统的内存管理**
>
> 由于当前深度学习框架中的大多数运算符要求张量存储在连续内存中，以前的 LLM 服务系统也将一个请求的 KV cache 作为跨不同位置的**连续张量**存储。

> 由于 LLM 的输出长度不可预测，它们根据请求的**最大可能序列长度**为请求**静态分配内存块**，而不管请求的实际输入或最终输出长度。

---

## 3.7 图 3 说明：内存浪费类型

### Figure 3 描述

> **Figure 3: KV cache memory management in existing systems. Three types of memory wastes – reserved, internal fragmentation, and external fragmentation – exist that prevent other requests from fitting into the memory.**

**示例场景**：
- 请求 A：最大序列长度 2048
- 请求 B：最大序列长度 512

**三种内存浪费**：

| 浪费类型 | 描述 | 特点 |
|----------|------|------|
| **预留 (Reserved)** | 为未来 token 预留的空间 | 在请求期间持续占用 |
| **内部碎片 (Internal Fragmentation)** | 实际长度 < 最大长度导致的浪费 | 请求完成后才知道 |
| **外部碎片 (External Fragmentation)** | 不同大小块分配导致的碎片 | 服务前就已知，永远无法使用 |

**关键观察**：
- 同一 token 在不同位置有不同的 KV cache（位置依赖性）
- 预留内存虽最终使用，但在请求期间占用可被其他请求使用的空间

### 中文翻译

> **图 3：现有系统中的 KV cache 内存管理。存在三种类型的内存浪费——预留、内部碎片和外部碎片——阻止其他请求适应内存。**

---

## 3.8 内存浪费统计

### English (Original)

> We visualize the average percentage of memory wastes in our experiments in Fig. 2, revealing that **the actual effective memory in previous systems can be as low as 20.4%**.

### 中文翻译

> 我们在图 2 中可视化了实验中内存浪费的平均百分比，显示**以前系统中的实际有效内存可能低至 20.4%**。

---

## 3.9 压缩方案的局限性

### English (Original)

> Although **compaction** has been proposed as a potential solution to fragmentation, performing compaction in a performance-sensitive LLM serving system is **impractical due to the massive KV cache**.

> Even with compaction, the pre-allocated chunk space for each request **prevents memory sharing specific to decoding algorithms** in existing memory management systems.

### 中文翻译

> 尽管**压缩**已被提议作为碎片化的潜在解决方案，但在性能敏感的 LLM 服务系统中执行压缩是**不切实际的**，因为 KV cache 非常庞大。

> 即使有压缩，为每个请求预分配的块空间也**阻止了现有内存管理系统中特定于解码算法的内存共享**。

---

## 3.10 内存挑战总结

| 挑战 | 描述 | 现有系统问题 |
|------|------|--------------|
| **大型 KV Cache** | 单请求可达 1.6 GB | 限制批量大小的核心因素 |
| **计算增长快于内存** | FLOPS 2× vs 内存不变 | 内存瓶颈将加剧 |
| **复杂解码算法** | 需要共享 KV Cache | 无法共享，内存浪费 |
| **未知长度** | 输入输出长度不确定 | 静态预分配导致浪费 |
| **碎片化** | 内部和外部碎片 | 有效内存低至 20.4% |

---

## 导航

- **上一部分**: [Part 2 - 背景](part2-background.md)
- **下一部分**: [Part 4 - 方法：PagedAttention](part4-method-pagedattention.md)
- **返回目录**: [README.md](README.md)
