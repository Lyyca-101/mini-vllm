# Qwen3-MoE grouped GPTQ W4A16 CuTe V0

## 范围

V0 对应 Qwen3-30B-A3B checkpoint 中一次 expert `gate_proj` 或
`up_proj`：

```text
activation:      [sum(M_e), 2048]       FP16
qweight:         [128, 256, 768]        packed INT4
qzeros:          [128, 16, 96]          packed legacy GPTQ zero
scales:          [128, 16, 768]         FP16
g_idx:           [128, 2048]            INT32
expert_offsets:  [129]                  INT32
output:          [sum(M_e), 768]        FP32
group_size = 128, top_k = 8
```

它是单个 gate 或 up projection，不包含另一个 projection、SwiGLU activation
或 down projection。

## 对照实现

- `per_expert`：对每个 active expert 调用已经单独验证的 dense CuTe W4A16
  kernel，最后 concatenate。它保留逐 expert 输出分配、Python/C++ 调用和 kernel
  launch。
- `grouped`：一个 metadata kernel 在 GPU 上从 dynamic expert offsets 构造
  tile prefix，随后一次 grouped W4A16 主 kernel launch。
- correctness oracle：逐 expert legacy GPTQ 反量化和 FP32 PyTorch matmul。

两条计时路径都包含输出 allocation。JIT 编译、公开接口输入校验、routing、
dispatch 和 correctness comparison 不在 CUDA Event 区间内。

## V0 kernel

- output tile `64x64`，K tile 128，256 threads/CTA。
- packed INT4 unpack、`raw_zero + 1` 解码和 scale 应用融合在主 kernel。
- activation 和反量化后的 FP16 weight tile 放入 shared memory。
- CUDA cores 执行 FP32 accumulator 内积；V0 尚未使用 tensor-core MMA。
- 空 expert 不生成有效 tile；主 kernel 用扁平 tile id 二分 expert tile prefix。

## 正确性

完整 8-case benchmark 的两个计时阶段都通过
`rtol=2e-2, atol=2e-2` 的 FP32 oracle 比较。最大绝对误差为
`0.005409`。CUDA targeted test 还覆盖 128 experts 中大量空 expert 和
`M_e=65` 的非整 `BLOCK_M=64` 尾部。

## 环境与复现

- benchmark base commit：`8fd6d638b812b9b8a92bc10baacbb52dd782ee16`
- benchmark worktree：dirty（benchmark、结果和本文档尚未提交）
- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- CUTLASS/CuTe target：SM80，`-O3`
- warmup：20
- samples：100 CUDA Event measurements

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_grouped_w4a16.py \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_grouped_w4a16_v0_a800.json
```

原始 avg/P50/P90/P99、throughput、TFLOPS、expert ranges 和误差保存在
`results/moe_grouped_w4a16_v0_a800.json`。没有可用的 NCU performance
counters，因此 `bandwidth_gb_per_s` 保持 `null`。

## A800 P50

| Tokens | Routing | Active experts | Expert token range | Per-expert (ms) | Grouped (ms) | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 128 | uniform | 128 | 2--16 | 47.843327 | 2.951168 | 16.21x |
| 128 | skewed | 113 | 1--67 | 42.465792 | 2.576384 | 16.48x |
| 512 | uniform | 128 | 20--45 | 51.687937 | 2.958336 | 17.47x |
| 512 | skewed | 128 | 2--253 | 48.628735 | 3.716096 | 13.09x |
| 2048 | uniform | 128 | 103--154 | 52.430847 | 6.774784 | 7.74x |
| 2048 | skewed | 128 | 20--980 | 53.351425 | 6.777856 | 7.87x |
| 4096 | uniform | 128 | 221--319 | 52.308990 | 12.256256 | 4.27x |
| 4096 | skewed | 128 | 54--1971 | 57.234432 | 12.681216 | 4.51x |

Grouped average throughput 从 T=128 的约 1.1--1.2 TFLOPS 增长到 T=4096 的
8.1--8.4 TFLOPS。

## 结论

### 已测事实

- T=128/512 时，grouped P50 为 2.58--3.72 ms，逐 expert baseline 为
  42.47--51.69 ms；合并 launch 带来 13.09--17.47x 加速。
- T=2048/4096 时 grouped 延迟随 assignments 明显增长，加速收窄为
  4.27--7.87x。
- 此前同 shape 的 FP16 SM80 tensor-core grouped GEMM 在 T=4096 达到约
  119--130 TFLOPS；当前 W4A16 V0 只有约 8.1--8.4 TFLOPS。两者权重格式和
  dequant 工作不同，不能作为等价 kernel 的直接加速比。

### 推断

小 case 仍明显受逐 expert launch/scheduling 影响，grouped 调度已经解决其中大部
分开销。大 case 的 throughput 在约 8 TFLOPS 附近趋缓，结合 V0 明确使用 CUDA
core 标量 FMA，可推断主 kernel 的 SIMT 内积已成为下一阶段的主要限制。由于
NCU counters 不可用，这不是正式的 hardware compute-bound 分类。

下一步保留现有 GPU tile-prefix scheduler，将 shared-memory FP16 tiles 接入
SM80 CuTe tensor-core MMA；完成正确性后重新测同一 JSON case grid。metadata
微调和更复杂的 dispatch 融合暂不优先。
