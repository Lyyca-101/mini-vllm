# Part 2: 背景 (Background)

---

## 2.1 基于 Transformer 的大语言模型

### English (Original)

> **2.1 Transformer-Based Large Language Models**
>
> The task of language modeling is to model the probability of a list of tokens $(x_1, ..., x_n)$. Since language has a natural sequential ordering, it is common to factorize the joint probability over the whole sequence as the product of conditional probabilities (a.k.a. autoregressive decomposition):

```
P(x) = P(x₁) · P(x₂|x₁) ··· P(xₙ|x₁, ..., xₙ₋₁)
```

### 中文翻译

> **2.1 基于 Transformer 的大语言模型**
>
> 语言建模的任务是对 token 列表 (x₁, ..., xₙ) 的概率进行建模。由于语言具有自然的顺序性，通常将整个序列的联合概率分解为条件概率的乘积（也称为自回归分解）：

---

## 2.2 Self-Attention 层计算

### English (Original)

> Transformers have become the de facto standard architecture for modeling the probability above at a large scale. The most important component of a Transformer-based language model is its **self-attention layers**.

> For an input hidden state sequence $(x_1, ..., x_n) \in \mathbb{R}^{n \times d}$, a self-attention layer first applies linear transformations on each position $i$ to get the query, key, and value vectors:

```
q_i = W_q x_i,  k_i = W_k x_i,  v_i = W_v x_i
```

### 中文翻译

> Transformer 已成为大规模建模上述概率的事实标准架构。基于 Transformer 的语言模型最重要的组件是其 **self-attention 层**。

> 对于输入隐藏状态序列 (x₁, ..., xₙ) ∈ ℝ^(n×d)，self-attention 层首先在每个位置 i 上应用线性变换以获得查询、键和值向量：

---

## 2.3 注意力分数计算

### English (Original)

> Then, the self-attention layer computes the attention score $a_{ij}$ by multiplying the query vector at one position with all the key vectors before it and compute the output $o_i$ as the weighted average over the value vectors:

```
a_ij = exp(q_i^T k_j / √d) / Σ_{t=1}^{i} exp(q_i^T k_t / √d)
o_i = Σ_{j=1}^{i} a_ij v_j
```

### 中文翻译

> 然后，self-attention 层通过将一个位置的查询向量与其之前所有键向量相乘来计算注意力分数 $a_{ij}$，并将输出 $o_i$ 计算为值向量的加权平均：

---

## 2.4 位置独立操作

### English (Original)

> Besides the computation in Eq. 4, all other components in the Transformer model, including the embedding layer, feed-forward layer, layer normalization, residual connection, output logit computation, and the query, key, and value transformation in Eq. 2, are all applied independently position-wise in a form of $y_i = f(x_i)$.

### 中文翻译

> 除了方程 4 中的计算外，Transformer 模型中的所有其他组件，包括嵌入层、前馈层、层归一化、残差连接、输出 logit 计算以及方程 2 中的查询、键和值变换，都以 $y_i = f(x_i)$ 的形式独立地应用于每个位置。

---

## 2.5 LLM 服务与自回归生成

### English (Original)

> **2.2 LLM Service & Autoregressive Generation**
>
> Once trained, LLMs are often deployed as a conditional generation service (e.g., completion API or chatbot).

> A request to an LLM service provides a list of **input prompt tokens** $(x_1, ..., x_n)$, and the LLM service generates a list of **output tokens** $(x_{n+1}, ..., x_{n+T})$ according to Eq. 1.

> We refer to the concatenation of the prompt and output lists as **sequence**.

### 中文翻译

> **2.2 LLM 服务与自回归生成**
>
> 一旦训练完成，LLM 通常被部署为条件生成服务（例如，补全 API 或聊天机器人）。

> 对 LLM 服务的请求提供一列**输入 prompt token** (x₁, ..., xₙ)，LLM 服务根据方程 1 生成一列**输出 token** (x_{n+1}, ..., x_{n+T})。

> 我们将 prompt 和输出列表的连接称为**序列**。

---

## 2.6 KV Cache 概念

### English (Original)

> Due to the decomposition in Eq. 1, the LLM can only sample and generate new tokens one by one, and the generation process of each new token depends on all the previous tokens in that sequence, specifically their **key and value vectors**.

> In this sequential generation process, the key and value vectors of existing tokens are often **cached for generating future tokens**, known as **KV cache**.

> Note that the KV cache of one token depends on all its previous tokens. This means that **the KV cache of the same token appearing at different positions in a sequence will be different**.

### 中文翻译

> 由于方程 1 中的分解，LLM 只能逐个采样和生成新 token，每个新 token 的生成过程依赖于该序列中所有先前的 token，特别是它们的**键和值向量**。

> 在这个顺序生成过程中，现有 token 的键和值向量通常**被缓存以用于生成未来的 token**，称为 **KV cache**。

> 注意，一个 token 的 KV cache 依赖于它之前的所有 token。这意味着**同一 token 在序列中不同位置出现时，其 KV cache 将不同**。

---

## 2.7 两个生成阶段

### Prompt 阶段

### English (Original)

> **The prompt phase** takes the whole user prompt $(x_1, ..., x_n)$ as input and computes the probability of the first new token $P(x_{n+1}|x_1, ..., x_n)$.

> During this process, also generates the key vectors $k_1, ..., k_n$ and value vectors $v_1, ..., v_n$.

> Since prompt tokens $x_1, ..., x_n$ are all known, the computation of the prompt phase can be **parallelized using matrix-matrix multiplication operations**. Therefore, this phase can efficiently use the parallelism inherent in GPUs.

### 中文翻译

> **Prompt 阶段**将整个用户 prompt (x₁, ..., xₙ) 作为输入，并计算第一个新 token 的概率 P(x_{n+1}|x₁, ..., xₙ)。

> 在此过程中，还生成键向量 k₁, ..., kₙ 和值向量 v₁, ..., vₙ。

> 由于 prompt token x₁, ..., xₙ 都是已知的，prompt 阶段的计算可以**使用矩阵-矩阵乘法操作进行并行化**。因此，该阶段可以高效利用 GPU 固有的并行性。

### 自回归生成阶段

### English (Original)

> **The autoregressive generation phase** generates the remaining new tokens sequentially.

> At iteration $t$, the model takes one token $x_{n+t}$ as input and computes the probability $P(x_{n+t+1}|x_1, ..., x_{n+t})$ with the key vectors $k_1, ..., k_{n+t}$ and value vectors $v_1, ..., v_{n+t}$.

> Note that the key and value vectors at positions 1 to $n+t-1$ are **cached at previous iterations**, only the new key and value vector $k_{n+t}$ and $v_{n+t}$ are computed at this iteration.

> This phase completes either when the sequence reaches a maximum length or when an end-of-sequence (`<eos>`) token is emitted.

> The computation at different iterations **cannot be parallelized** due to the data dependency and often uses **matrix-vector multiplication**, which is less efficient.

> As a result, this phase severely **underutilizes GPU computation** and becomes **memory-bound**, being responsible for most portion of the latency of a single request.

### 中文翻译

> **自回归生成阶段**按顺序生成剩余的新 token。

> 在第 $t$ 次迭代中，模型输入一个 token $x_{n+t}$，并结合键向量 $k_1, ..., k_{n+t}$ 和值向量 $v_1, ..., v_{n+t}$ 来计算概率 $P(x_{n+t+1}|x_1, ..., x_{n+t})$。

> 注意，位置 1 到 $n+t-1$ 的键（Key）和值（Value）向量在**之前的迭代中已缓存**，本次迭代仅计算新的键向量 $k_{n+t}$ 和值向量 $v_{n+t}$。

> 当序列达到最大长度或输出结束符（`<eos>`）时，此阶段结束。

> 由于存在数据依赖性，不同迭代之间的计算**无法并行化**，且通常采用效率较低的**矩阵-向量乘法**。

> 因此，此阶段的 **GPU 计算资源利用率严重不足**，并受限于**显存带宽（Memory-bound）**，这是导致单次请求延迟的主要原因。

---

## 2.8 LLM 的批处理技术

### English (Original)

> **2.3 Batching Techniques for LLMs**
>
> The compute utilization in serving LLMs can be improved by **batching multiple requests**.

> Because the requests share the same model weights, the overhead of moving weights is amortized across the requests in a batch, and can be overwhelmed by the computational overhead when the batch size is sufficiently large.

### 中文翻译

> **2.3 LLM 的批处理技术**
>
> 通过**批处理多个请求**可以提高服务 LLM 的计算利用率。

> 因为请求共享相同的模型权重，移动权重的开销在批次中的请求之间分摊，当批量大小足够大时，可以被计算开销所淹没。

---

## 2.9 批处理的挑战

### English (Original)

> However, batching the requests to an LLM service is non-trivial for two reasons:

> 1. **Different arrival times**: The requests may arrive at different times. A naive batching strategy would either make earlier requests wait for later ones or delay the incoming requests until earlier ones finish, leading to significant queueing delays.

> 2. **Different lengths**: The requests may have vastly different input and output lengths. A straightforward batching technique would pad the inputs and outputs of the requests to equalize their lengths, wasting GPU computation and memory.

### 中文翻译

> 然而，将请求批处理到 LLM 服务并非易事，有两个原因：

> 1. **不同的到达时间**：请求可能在不同的时间到达。简单的批处理策略要么让较早的请求等待较晚的请求，要么延迟传入的请求直到较早的请求完成，导致显著的排队延迟。

> 2. **不同的长度**：请求可能有截然不同的输入和输出长度。直接的批处理技术会将请求的输入和输出填充到相同的长度，浪费 GPU 计算和内存。

---

## 2.10 细粒度批处理机制

### English (Original)

> To address this problem, **fine-grained batching mechanisms**, such as **cellular batching** and **iteration-level scheduling**, have been proposed.

> Unlike traditional methods that work at the request level, these techniques operate at the **iteration level**.

> After each iteration:
> - **Completed requests are removed** from the batch
> - **New ones are added**

> Therefore, a new request can be processed after waiting for a **single iteration**, not waiting for the entire batch to complete.

> Moreover, with special GPU kernels, these techniques **eliminate the need to pad** the inputs and outputs.

> By reducing the queueing delay and the inefficiencies from padding, the fine-grained batching mechanisms significantly **increase the throughput of LLM serving**.

### 中文翻译

> 为了解决这个问题，提出了**细粒度批处理机制**，如**蜂窝批处理**和**迭代级调度**。

> 与在请求级别工作的传统方法不同，这些技术在**迭代级别**操作。

> 每次迭代后：
> - **完成的请求从批次中移除**
> - **添加新的请求**

> 因此，新请求可以在等待**单次迭代**后处理，而不是等待整个批次完成。

> 此外，通过特殊的 GPU 内核，这些技术**消除了填充**输入和输出的需要。

> 通过减少排队延迟和填充带来的低效，细粒度批处理机制显著**提高了 LLM 服务的吞吐量**。

---

## 2.11 生成阶段对比总结

| 特性 | Prompt 阶段 | 自回归生成阶段 |
|------|-------------|----------------|
| **输入** | 整个 prompt | 单个 token |
| **计算类型** | 矩阵-矩阵乘法 | 矩阵-向量乘法 |
| **并行性** | 高（可并行化） | 低（顺序依赖） |
| **GPU 利用率** | 高 | 低 |
| **瓶颈** | 计算 | 内存带宽 |
| **KV Cache** | 生成所有 | 增量更新 |

---

## 导航

- **上一部分**: [Part 1 - 引言](part1-introduction.md)
- **下一部分**: [Part 3 - 内存挑战](part3-memory-challenges.md)
- **返回目录**: [README.md](README.md)
