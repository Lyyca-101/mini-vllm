# Ampere RTX 30 系列与 A100 的硬件差异

## 结论

RTX 30 系列和 A100 虽然都属于 NVIDIA Ampere 时代，但它们不是“同一张卡的消费版和服务器版”。RTX 30 系列主要是 GA10x 路线，面向游戏、图形、创作和轻量 AI；A100 是 GA100 路线，面向 AI、HPC 和数据中心。

对本项目来说，最重要的判断是：

- RTX 30 系列适合本地 correctness、小 shape 调试、Triton/CUDA 原型验证。
- A100 更适合正式 LLM inference kernel benchmark、Nsight Compute profiling、PagedAttention/MoE/INT4 GEMM 性能结论。
- 同一个 kernel 在 `sm_86` RTX 30 和 `sm_80` A100 上的表现不能直接等价，需要分别记录平台。

## 快速对比

| 维度 | RTX 30 系列 Ampere | A100 |
| --- | --- | --- |
| 芯片路线 | GA10x，例如 RTX 3090/3080/3070 | GA100 |
| 目标场景 | 游戏、图形、创作、轻量 AI | AI、HPC、数据中心 |
| Compute Capability | `sm_86` | `sm_80` |
| 显存 | GDDR6 / GDDR6X | HBM2 / HBM2e |
| 典型容量 | RTX 3080: 10/12GB；RTX 3090: 24GB | 40GB / 80GB |
| 显存带宽 | RTX 3090 约 936 GB/s 级别 | A100 40GB 约 1555 GB/s；A100 80GB 更高 |
| L2 cache | 远小于 A100，GA102 级别约数 MB | 40MB |
| Tensor Core | 第三代 Tensor Core，GA10x 面积优化版本 | 第三代 Tensor Core，数据中心完整能力 |
| FP64 | 很弱，不适合 HPC FP64 | 强 FP64，并支持 FP64 Tensor Core |
| RT Core | 有第二代 RT Core | 无图形 RT Core |
| ECC/可靠性 | 消费级可靠性设计 | 数据中心 ECC / 隔离能力 |
| MIG | 无 | 支持最多 7 个 MIG 实例 |
| 多卡互联 | 少数型号如 RTX 3090 支持 NVLink，偏消费场景 | NVLink/NVSwitch 数据中心扩展 |

## 芯片路线

A100 使用 GA100 芯片。NVIDIA A100 架构白皮书中说明 GA100 基于 TSMC 7nm N7，包含 542 亿晶体管，die size 为 826 mm²。

RTX 30 高端卡使用 GA102/GA10x 路线。NVIDIA GA102 白皮书中说明 GA102 基于 Samsung 8nm 8N，包含 283 亿晶体管，die size 为 628.4 mm²。

这说明二者虽然同属 Ampere，但设计目标明显不同：

- GA100 更重视 AI/HPC、HBM、高可靠性、多实例、多卡扩展。
- GA10x 更重视图形、RT Core、显示/视频、消费级功耗与成本。

## Compute Capability

NVIDIA CUDA GPU 列表中：

- A100: compute capability `8.0`
- RTX 30 系列: compute capability `8.6`

编译 CUDA kernel 时需要区分：

```bash
# A100
-gencode arch=compute_80,code=sm_80

# RTX 30
-gencode arch=compute_86,code=sm_86
```

Triton / PyTorch extension / 自写 CUDA kernel 的 benchmark 结果都应该记录 `sm_80` 或 `sm_86`。尤其是 Tensor Core 指令、cache 行为、occupancy 和寄存器限制，不应在两类 GPU 之间直接照搬结论。

## 显存体系

A100 的显存体系更适合 LLM inference kernel profiling：

- A100 40GB 使用 HBM2。
- A100 40GB 显存带宽约 1555 GB/s。
- A100 有 40MB L2 cache。

RTX 30 系列使用 GDDR6/GDDR6X：

- RTX 3090: 24GB GDDR6X，384-bit。
- RTX 3080/3080 Ti: 10/12GB GDDR6X。
- 显存容量和 L2 cache 都明显小于 A100。

对本项目的意义：

- PagedAttention decode 经常受 KV cache 读取、block table 索引和 memory bandwidth 影响。
- MoE dispatch/combine 经常受 irregular memory access 和 buffer layout 影响。
- INT4 dequant GEMM 既看 Tensor Core/ALU，也看权重解包和 scale 读取的带宽。

因此，本地 RTX 30 系列可以帮助调通 kernel，但 A100 更适合得出较可信的 LLM inference 性能结论。

## Tensor Core 与精度支持

RTX 30 系列和 A100 都有第三代 Tensor Core，都支持 Ampere 时代的重要低精度能力，例如 FP16、BF16、TF32、INT8、INT4 和结构化稀疏相关能力。

但 A100 的 Tensor Core 能力更完整：

- A100 支持 FP64 Tensor Core。
- A100 面向 AI/HPC 设计，数据中心算子和库生态更成熟。
- A100 对 TF32、BF16、FP16、INT8、INT4、2:4 structured sparsity 都是核心能力。

GA10x 白皮书中特别说明，GA10x Tensor Core 支持 TF32/BF16 等新数据类型，但不包含 A100 提供的 FP64 Tensor Core 加速。

对本项目的意义：

- 做 FP16/BF16 attention、INT4 dequant GEMM，RTX 30 和 A100 都可以用于开发。
- 做可写入简历或报告的数据中心 GPU profiling，优先使用 A100。
- 做 FP64/HPC 相关实验时，RTX 30 不合适。

## RT Core 与图形能力

RTX 30 系列有第二代 RT Core，并且大量设计服务于图形渲染、实时光追、DLSS、视频编码/解码、显示输出等场景。

A100 不面向图形显示，不提供消费级图形卡意义上的 RT Core。它的重点是：

- AI training / inference
- HPC
- data analytics
- HBM
- ECC
- MIG
- NVLink/NVSwitch

对本项目来说，RTX 30 的 RT Core、显示和视频能力基本不是核心收益。

## 可靠性、MIG 与数据中心能力

A100 支持 MIG，可以把一张 GPU 切成最多 7 个 GPU instances。MIG 面向云服务和多租户场景，提供更细粒度的资源隔离和 QoS。

A100 还强调数据中心可靠性，包括 HBM2、L2、L1、register file 等结构的 ECC/错误检测能力。

RTX 30 的 GDDR6X 有 EDR（Error Detection and Replay）机制，主要用于检测和重放 GDDR6X 数据链路传输错误，服务于高频显存和超频稳定性；它不等价于 A100 的数据中心 ECC 可靠性设计。

对本项目来说：

- 单人单卡开发时，MIG 不是必需。
- 做云上 benchmark 或多租户环境时，A100 的隔离和可靠性更适合。
- 长时间 profiling / benchmark 更推荐数据中心卡。

## 多卡互联

A100 的 NVLink/NVSwitch 是数据中心扩展能力的一部分，适合多 GPU 训练、推理、tensor parallel、expert parallel 等场景。

RTX 30 系列中只有少数型号如 RTX 3090 支持 NVLink，且主要是消费/工作站语境，不能等价于 A100/HGX/DGX 的数据中心互联能力。

当前项目短期以单卡 kernel 开发为主，因此多卡互联不是第一优先级。但如果后续做：

- tensor parallel
- expert parallel
- 多卡 MoE dispatch
- 大模型 serving

则 A100/A800/H100 这类数据中心平台更合适。

## 对当前 CUDA kernel 路线的影响

### 本地 RTX 30 系列适合做

- correctness test。
- 小 shape kernel 调试。
- Triton/CUDA 原型。
- 基础 GEMM、attention、dispatch microbenchmark。
- 快速验证 benchmark 脚本是否可用。

### A100 适合做

- PagedAttention decode profiling。
- KV cache memory-bound 分析。
- MoE dispatch/combine benchmark。
- INT4 dequant GEMM 正式性能数据。
- Nsight Compute 指标收集。
- GuideLLM serving benchmark。
- 简历和报告中的正式硬件平台数据。

### 需要避免的误区

- 不要把 RTX 30 上的小 shape 加速比直接写成 A100 结论。
- 不要只看 CUDA core 数量判断 LLM inference 性能。
- 不要忽略显存容量、带宽、L2 cache、SM 架构差异。
- 不要把 RTX 30 的 `sm_86` 和 A100 的 `sm_80` 当成完全相同的 Ampere。

## 推荐实验策略

```text
本地 RTX 3050/3090/30 系列
  -> correctness
  -> small-shape benchmark
  -> 快速原型

AutoDL A100-40GB
  -> 正式 benchmark
  -> Nsight Compute profiling
  -> medium-shape / LLM-like workload
  -> 简历数据

A800/H20
  -> 大显存压力测试
  -> 更高并发
  -> 更长上下文
  -> MoE 大 shape
```

## 和 TODO.md 的对应关系

本项目近期三条 kernel 主线分别受硬件差异影响：

- Paged Decode Attention：A100 的 HBM、L2 cache、sm80 对正式数据更重要。
- MoE Dispatch / Grouped GEMM：A100 更能体现 dispatch/combine 和 Tensor Core GEMM 的真实 serving 压力。
- W4A16 / INT4 Dequant GEMM：RTX 30 可做原型，A100 更适合得出数据中心结论。

因此，推荐开发节奏是：

1. RTX 30 / 本地 GPU 写 correctness 和最小 kernel。
2. A100 跑 Nsight Compute 和标准 benchmark。
3. 根据 A100 结果回头优化 kernel。

## 参考资料

- NVIDIA, [NVIDIA A100 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/a100/)
- NVIDIA, [NVIDIA A100 Tensor Core GPU Architecture Whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/nvidia-ampere-architecture-whitepaper.pdf)
- NVIDIA, [NVIDIA Ampere GA102 GPU Architecture Whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf)
- NVIDIA, [GeForce RTX 3090 Graphics Card Specs](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090/)
- NVIDIA, [GeForce RTX 3080 / 3080 Ti Specs](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3080-3080ti/)
- NVIDIA Developer, [CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus)
