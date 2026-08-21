# MoE Dispatch and Combine Playground

该目录用于 Qwen3-30B-A3B MoE token routing、dispatch、combine 和后续
CUTLASS/CuTe grouped GEMM 实验。

当前 correctness-first 契约：

~~~text
hidden_states       [T, 2048]       FP16/BF16
expert_ids          [T, 8]          INT32/INT64
router_weights      [T, 8]          floating point
dispatched_hidden   [T * 8, 2048]
expert_offsets      [129]           INT64
route_positions     [T, 8]          INT64, original route -> dispatched row
combined_output     [T, Hout]       FP32 oracle
~~~

reference 提供：

- Qwen3 shape 的 deterministic uniform/skewed routing workload。
- 按 expert id 稳定分组的 dispatch，保留 token/route 反向索引。
- router-weighted FP32 combine。
- 每个 expert 的 routed-token histogram。

运行 CPU correctness tests：

```bash
/root/miniconda3/bin/python -B \
  -m unittest tests.kernels.test_moe_reference -v
```

`cutlass_moe_combine.cu` 是 combine V0：固定 `H=2048`、`top-k=8`、FP16
输入/输出，一个 CTA 处理一个原 token，FP32 累加。它直接读取 8 个 dispatched
rows，不物化 `[T, 8, 2048]` FP32 gather。

运行 CUDA correctness tests：

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
/root/miniconda3/bin/python -B \
  -m unittest tests.kernels.test_cutlass_moe_combine -v
```

`cutlass_moe_dispatch.cu` 是 stable dispatch V1，拆分为：

- 256 assignments/block 的 128-expert histogram。
- expert offsets 与 block-local offsets prefix scan。
- stable route metadata scatter 和 128-bit hidden-state scatter。

公开接口输出与 PyTorch stable-sort reference 相同的 expert/token/route 顺序；
metadata 使用 INT32，Router weights 直接接受 FP16 或 FP32 并保持输入 dtype。
CUDA tests 覆盖单 token、恰好/非恰好 256 assignments、
uniform/skewed routing。

独立 benchmark 入口为
`benchmarks/kernel_bench/bench_moe_dispatch.py`，分别计时 histogram、prefix、
scatter、full dispatch 和 combine。下一步进入 grouped GEMM，不把 expert GEMM
时间混入已建立的 dispatch/combine 基线。

`cutlass_grouped_gemm.cu` 是 SM80 tensor-core grouped GEMM V0。输入是 stable
dispatch buffer `[assignments, 2048]`、expert-major FP16 GEMM weights
`[128, 2048, 768]` 和 129-entry expert offsets。GPU metadata kernel 直接构造
128 个 CUTLASS problems 和 pointer arrays，不把动态 `M_e` 同步回 CPU。

V0 对应真实 checkpoint 中一次 `gate_proj` 或 `up_proj`，不是完整 SwiGLU expert
MLP。独立入口为：

```bash
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_grouped_gemm.py --list-cases
```

`grouped_w4a16_reference.py` 将同一套动态 expert offsets 接到真实 legacy GPTQ
权重布局：`qweight [E,K/8,N]`、`qzeros [E,G,N/8]`、`scales [E,G,N]`
和 `g_idx [E,K]`。它逐 expert 反量化并执行 FP32 matmul，是后续 grouped
W4A16 CUDA kernel 的精度 oracle；首个目标形状为 gate/up 的 `K=2048,N=768`。

`cutlass_grouped_w4a16.cu` 共享同一套模板化 CuTe kernel，实例化 gate/up V3
和 down V1：

- 固定 `E=128,K=2048,N=768,group_size=128`，FP16 activation/scale 和
  legacy GPTQ INT4 packed weight。
- GPU metadata kernel 从 dynamic expert offsets 构造 tile prefix；主 kernel
  用扁平 tile id 定位 expert，不把 offsets 同步回 CPU。
- 只接受真实 Qwen3 GPTQ checkpoint 对应的 `desc_act=false` canonical `g_idx`；
  Python 公开入口会显式校验该契约。
- fused packed-word unpack/dequant，不物化完整 FP16 expert weight。
- 使用 SM80 `m16n8k16` tensor-core MMA，FP32 accumulate/output。
- V3 将 N tile 从 64 扩大到 128，把每个 row tile 的 activation 重复加载次数
  减半；hidden/weight shared layouts 分别为 `64x128` 和 `128x128`，
  合计使用 48 KiB static shared memory。
- `BlockN=threads=128` 使每个线程固定负责一个 N 列，zero/scale 直接保存在
  寄存器中，不再需要 shared broadcast barrier。
- activation 继续通过单 stage `cp.async` 写入 shared memory，并与当前 K tile
  的 INT4 dequant 重叠。
- down 固定 `E=128,K=768,N=2048,group_size=128`，对应真实 checkpoint 的
  `down_proj` GPTQ 权重；调度、在线反量化和 MMA 路径与 gate/up 共用。

benchmark 的显式 `predequantized` phase 复用同一 scheduler/MMA，从离线
`[E,N,K]` FP16 权重加载，用于判断在线 dequant 与额外权重流量的取舍；它不是
公开推理接口。V3 的设计、A800 数据和完整 expert MLP 影响记录在
`docs/kernel_notes/moe_grouped_w4a16_cutlass_v3.md`。

运行 CUDA correctness test：

```bash
/root/miniconda3/bin/python -B \
  -m unittest tests.kernels.test_cutlass_grouped_w4a16 -v
```

运行 Down Projection benchmark：

```bash
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_grouped_w4a16.py \
  --projection down --list-cases
```

完整 Expert Compute V1 依次执行 grouped gate、grouped up、vectorized CUDA
SwiGLU 和 grouped down。gate/up 与 down 均输出 FP32，SwiGLU 将中间值转换为
FP16 以满足 down 输入契约。完整路径包含 3 个 metadata kernel、3 个 grouped
W4A16 主 kernel 和 1 个 SwiGLU kernel。

```bash
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_expert_compute.py --list-cases
```

## MoE Router

`moe_router_reference` 实现真实 Qwen3-MoE Router：FP16/BF16 linear 输出
`[T,128]` logits，FP32 softmax，top-k(8)，selected-weight normalization，
最后将 routing weights 转回 logits dtype。它与 synthetic routing workload
生成器分离。

`router_topk_match` 分别报告 per-token top-k set 和 order match rate。
无卡期间运行：

```bash
/root/miniconda3/bin/python -B \
  -m unittest tests.kernels.test_moe_router_reference -v
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_router.py --list-cases
```

`cutlass_moe_router.cu` 已实现两阶段 V1：SM80 FP16 Tensor Core GEMM 输出
FP16 logits，随后由一-token/CTA CUDA kernel 以两级 warp reduction 完成确定性
top-k(8)，并直接对 selected logits 做 FP32 exp/归一化。公开 API 为
`cutlass_moe_router`；内部 GEMM 与 top-k launcher 可供 benchmark 独立计时。

运行 CUDA correctness tests：

```bash
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  -m unittest tests.kernels.test_cutlass_moe_router -v
```

接口、A800 分阶段 baseline 与下一优化方向记录在
`docs/kernel_notes/moe_router_cutlass_design.md`。

## Router → Dispatch V1

`cutlass_moe_router_dispatch` 将 Router V1 的 INT32 expert ids 和 FP16
router weights 直接交给 stable dispatch V1，不插入 dtype conversion 或 host
synchronization。联合 CUDA tests 同时检查 Router 精度和 dispatch 的 hidden、
weights、metadata 精确一致性：

```bash
/root/miniconda3/bin/python -B -m unittest tests.kernels.test_cutlass_moe_router_dispatch -v
```

联合 benchmark 分别测 PyTorch reference、Router、FP16-weight dispatch 和完整
链路：

```bash
/root/miniconda3/bin/python -B benchmarks/kernel_bench/bench_moe_router_dispatch.py --list-cases
```

## Indexed Dispatch → grouped W4A16 V0

`cutlass_moe_indexed_dispatch` 保留 stable expert/token/route metadata，但不再物化
`[T * 8, 2048]` dispatched hidden。随后
`cutlass_grouped_w4a16_indexed` 用排序后的 `token_indices` 直接读取原始
`[T, 2048]` hidden states。原 materialized dispatch 接口保持不变，便于回归和
基准对照。

该路径目前是显式实验接口，不默认启用。A800 实测只在 `T=4096` 获得
`0.35%--0.61%` 的 dispatch + gate projection P50 改善；`T<=512` 回退约
`1.4%--1.6%`。完整结果与决策见
`docs/kernel_notes/moe_indexed_dispatch_cutlass_v0.md`。
