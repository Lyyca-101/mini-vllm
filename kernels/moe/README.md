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

`cutlass_moe_dispatch.cu` 是 stable dispatch V0，拆分为：

- 256 assignments/block 的 128-expert histogram。
- expert offsets 与 block-local offsets prefix scan。
- stable route metadata scatter 和 128-bit hidden-state scatter。

公开接口输出与 PyTorch stable-sort reference 相同的 expert/token/route 顺序；
metadata 使用 INT32。CUDA tests 覆盖单 token、恰好/非恰好 256 assignments、
uniform/skewed routing。

独立 benchmark 入口为
`benchmarks/kernel_bench/bench_moe_dispatch.py`，分别计时 histogram、prefix、
scatter、full dispatch 和 combine。下一步进入 grouped GEMM，不把 expert GEMM
时间混入已建立的 dispatch/combine 基线。
