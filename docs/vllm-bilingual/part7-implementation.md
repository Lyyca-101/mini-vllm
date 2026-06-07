# Part 7: 实现 (Implementation)

---

## 7.1 系统概述

### English (Original)

> **5. Implementation**
>
> vLLM is an **end-to-end serving system** with a **FastAPI frontend** and a **GPU-based inference engine**.

> The frontend extends the **OpenAI API** interface, allowing users to customize sampling parameters for each request, such as the maximum sequence length and the beam width $k$.

### 中文翻译

> **5. 实现**
>
> vLLM 是一个**端到端的服务系统**，具有 **FastAPI 前端**和**基于 GPU 的推理引擎**。

> 前端扩展了 **OpenAI API** 接口，允许用户为每个请求自定义采样参数，如最大序列长度和束宽度 $k$。

---

## 7.2 代码规模

### English (Original)

> The vLLM engine is written in:
> - **8.5K lines of Python**
> - **2K lines of C++/CUDA code**

> We develop control-related components including the **scheduler** and the **block manager** in Python while developing **custom CUDA kernels** for key operations such as PagedAttention.

### 中文翻译

> vLLM 引擎使用以下语言编写：
> - **8.5K 行 Python**
> - **2K 行 C++/CUDA 代码**

> 我们使用 Python 开发控制相关组件，包括**调度器**和**块管理器**，同时为 PagedAttention 等关键操作开发**自定义 CUDA 内核**。

---

## 7.3 模型支持

### English (Original)

> For the model executor, we implement popular LLMs such as:
> - **GPT**
> - **OPT**
> - **LLaMA**

> using **PyTorch** and **Transformers**.

> We use **NCCL** for tensor communication across the distributed GPU workers.

### 中文翻译

> 对于模型执行器，我们实现了流行的 LLM，如：
> - **GPT**
> - **OPT**
> - **LLaMA**

> 使用 **PyTorch** 和 **Transformers**。

> 我们使用 **NCCL** 进行分布式 GPU 工作器之间的张量通信。

---

## 7.4 内核级优化

### English (Original)

> **5.1 Kernel-level Optimization**
>
> Since PagedAttention introduces memory access patterns that are not efficiently supported by existing systems, we develop several **GPU kernels for optimizing it**.

### 中文翻译

> **5.1 内核级优化**
>
> 由于 PagedAttention 引入了现有系统无法高效支持的内存访问模式，我们开发了几个 **GPU 内核来优化它**。

---

## 7.5 优化一：融合重塑和块写入

### English (Original)

> **(1) Fused reshape and block write.**

> In every Transformer layer, the new KV cache are:
> 1. **Split into blocks**
> 2. **Reshaped** to a memory layout optimized for block read
> 3. **Saved** at positions specified by the block table

> To minimize kernel launch overheads, we **fuse them into a single kernel**.

### 中文翻译

> **(1) 融合重塑和块写入。**

> 在每个 Transformer 层中，新的 KV cache 被：
> 1. **分割成块**
> 2. **重塑**为针对块读取优化的内存布局
> 3. **保存**在块表指定的位置

> 为了最小化内核启动开销，我们将它们**融合到单个内核中**。

---

## 7.6 优化二：融合块读取和注意力

### English (Original)

> **(2) Fusing block read and attention.**

> We adapt the attention kernel in **FasterTransformer** to:
> 1. **Read KV cache according to the block table**
> 2. **Perform attention operations on the fly**

> To ensure **coalesced memory access**, we assign a **GPU warp** to read each block.

> Moreover, we add support for **variable sequence lengths** within a request batch.

### 中文翻译

> **(2) 融合块读取和注意力。**

> 我们将 **FasterTransformer** 中的注意力内核适配为：
> 1. **根据块表读取 KV cache**
> 2. **即时执行注意力操作**

> 为了确保**合并内存访问**，我们分配一个 **GPU warp** 来读取每个块。

> 此外，我们添加了对请求批次内**可变序列长度**的支持。

---

## 7.7 优化三：融合块复制

### English (Original)

> **(3) Fused block copy.**

> Block copy operations, issued by the copy-on-write mechanism, may operate on **discontinuous blocks**.

> This can lead to **numerous invocations of small data movements** if we use the `cudaMemcpyAsync` API.

> To mitigate the overhead, we implement a kernel that **batches the copy operations for different blocks into a single kernel launch**.

### 中文翻译

> **(3) 融合块复制。**

> 由写时复制机制发出的块复制操作可能在**不连续的块**上操作。

> 如果我们使用 `cudaMemcpyAsync` API，这可能导致**大量小数据移动的调用**。

> 为了减轻开销，我们实现了一个内核，**将不同块的复制操作批处理到单个内核启动中**。

---

## 7.8 支持各种解码算法

### English (Original)

> **5.2 Supporting Various Decoding Algorithms**
>
> vLLM implements various decoding algorithms using **three key methods**:

| 方法 | 功能 | 使用场景 |
|------|------|----------|
| `fork` | 从现有序列创建新序列 | 并行采样、束搜索 |
| `append` | 向序列追加新 token | 每次解码迭代 |
| `free` | 删除序列 | 序列完成或被抢占 |

### 中文翻译

> **5.2 支持各种解码算法**
>
> vLLM 使用**三个关键方法**实现各种解码算法：

---

## 7.9 解码算法实现示例

### 并行采样 (Parallel Sampling)

### English (Original)

> For instance, in parallel sampling, vLLM:
> 1. Creates multiple output sequences from the single input sequence using the **`fork` method**
> 2. Adds new tokens to these sequences in every iteration with **`append`**
> 3. Deletes sequences that meet a stopping condition using **`free`**

### 中文翻译

> 例如，在并行采样中，vLLM：
> 1. 使用 **`fork` 方法**从单个输入序列创建多个输出序列
> 2. 在每次迭代中使用 **`append`** 向这些序列添加新 token
> 3. 使用 **`free`** 删除满足停止条件的序列

### 束搜索 (Beam Search)

> The same strategy is also applied in beam search and prefix sharing by vLLM.

> We believe **future decoding algorithms can also be supported by combining these methods**.

### 中文翻译

> 同样的策略也应用于 vLLM 中的束搜索和前缀共享。

> 我们相信**未来的解码算法也可以通过组合这些方法来支持**。

---

## 7.10 分布式执行

### English (Original)

> **4.6 Distributed Execution**
>
> Many LLMs have parameter sizes **exceeding the capacity of a single GPU**. Therefore, it is necessary to partition them across distributed GPUs and execute them in a **model parallel fashion**.

> vLLM is effective in distributed settings by supporting the widely used **Megatron-LM style tensor model parallelism strategy** on Transformers.

### 中文翻译

> **4.6 分布式执行**
>
> 许多 LLM 的参数大小**超过单个 GPU 的容量**。因此，有必要将它们分区到分布式 GPU 上并以**模型并行方式**执行。

> vLLM 通过支持 Transformer 上广泛使用的 **Megatron-LM 风格张量模型并行策略**在分布式设置中有效。

---

## 7.11 SPMD 执行模式

### English (Original)

> This strategy adheres to an **SPMD (Single Program Multiple Data)** execution schedule, wherein:
> - The linear layers are **partitioned** to perform block-wise matrix multiplication
> - The GPUs constantly **synchronize intermediate results** via an **all-reduce operation**

> Specifically, the attention operator is **split on the attention head dimension**, each SPMD process takes care of a subset of attention heads in multi-head attention.

### 中文翻译

> 该策略遵循 **SPMD（单程序多数据）** 执行调度，其中：
> - 线性层被**分区**以执行块级矩阵乘法
> - GPU 通过 **all-reduce 操作**不断**同步中间结果**

> 具体来说，注意力运算符在**注意力头维度上被分割**，每个 SPMD 进程负责多头注意力中的一部分注意力头。

---

## 7.12 分布式 KV Cache 管理

### English (Original)

> We observe that even with model parallel execution, each model shard still **processes the same set of input tokens**, thus requiring the **KV Cache for the same positions**.

> Therefore, vLLM features a **single KV cache manager** within the centralized scheduler, as in Fig. 4.

> Different GPU workers **share the manager**, as well as the **mapping from logical blocks to physical blocks**.

> This common mapping allows GPU workers to execute the model with the **physical blocks provided by the scheduler** for each input request.

> Although each GPU worker has the same physical block IDs, a worker only stores a **portion of the KV cache for its corresponding attention heads**.

### 中文翻译

> 我们观察到，即使使用模型并行执行，每个模型分片仍然**处理相同的输入 token 集合**，因此需要**相同位置的 KV Cache**。

> 因此，vLLM 在集中式调度器中具有**单个 KV cache 管理器**，如图 4 所示。

> 不同的 GPU 工作器**共享管理器**，以及**从逻辑块到物理块的映射**。

> 这种公共映射允许 GPU 工作器使用调度器为每个输入请求**提供的物理块**执行模型。

> 虽然每个 GPU 工作器具有相同的物理块 ID，但工作器只存储**其对应注意力头的 KV cache 的一部分**。

---

## 7.13 分布式执行流程

### English (Original)

> In each step, the scheduler:
> 1. First prepares the message with **input token IDs** for each request in the batch, as well as the **block table** for each request
> 2. **Broadcasts this control message** to the GPU workers
> 3. GPU workers start to execute the model with the input token IDs
> 4. In the attention layers, GPU workers **read the KV cache according to the block table**
> 5. During execution, GPU workers **synchronize the intermediate results** with the all-reduce communication primitive **without the coordination of the scheduler**
> 6. GPU workers **send the sampled tokens** of this iteration back to the scheduler

> In summary, GPU workers **do not need to synchronize on memory management** as they only need to receive all the memory management information at the beginning of each decoding iteration along with the step inputs.

### 中文翻译

> 在每一步中，调度器：
> 1. 首先为批次中的每个请求准备带有**输入 token ID** 的消息，以及每个请求的**块表**
> 2. 将此控制消息**广播**到 GPU 工作器
> 3. GPU 工作器开始使用输入 token ID 执行模型
> 4. 在注意力层中，GPU 工作器**根据块表读取 KV cache**
> 5. 在执行期间，GPU 工作器使用 all-reduce 通信原语**同步中间结果**，**无需调度器协调**
> 6. GPU 工作器将此迭代的**采样 token 发送**回调度器

> 总之，GPU 工作器**不需要在内存管理上同步**，因为它们只需要在每次解码迭代开始时与步骤输入一起接收所有内存管理信息。

---

## 7.14 实现总结

| 组件 | 技术 | 代码量 |
|------|------|--------|
| 前端 | FastAPI + OpenAI API | - |
| 控制组件 | Python | 8.5K 行 |
| CUDA 内核 | C++/CUDA | 2K 行 |
| 模型支持 | PyTorch + Transformers | - |
| 分布式通信 | NCCL | - |

### 内核优化

| 优化 | 目的 |
|------|------|
| 融合重塑和块写入 | 减少内核启动开销 |
| 融合块读取和注意力 | 确保合并内存访问 |
| 融合块复制 | 批量复制操作 |

### 解码算法支持

| 方法 | 功能 |
|------|------|
| `fork` | 创建新序列 |
| `append` | 追加 token |
| `free` | 删除序列 |

---

## 导航

- **上一部分**: [Part 6 - 方法：解码与调度](part6-method-decoding.md)
- **下一部分**: [Part 8 - 评估](part8-evaluation.md)
- **返回目录**: [README.md](README.md)
