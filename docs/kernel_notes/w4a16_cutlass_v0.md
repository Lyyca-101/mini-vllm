# W4A16 CuTe V0

## 范围

V0 是 correctness-first 的 legacy GPTQ W4A16 kernel，用 CUTLASS/CuTe 实现，
作为 `w4a16_triton_v0.md` 里 Triton V0 的对照实现。在同一个 CUDA kernel
中完成：

1. 沿 K 维从 `qweight` 解包 INT4 code（LSB-first，nibble 在 bit `4*(k%8)`）。
2. 沿 N 维从 `qzeros` 解包 raw zero，并执行 legacy GPTQ 的 `+1`（无 `0xF`
   wrap）。
3. 使用真实 `g_idx[k]` 读取 group-wise scale/zero。
4. 执行 A16 x W4 GEMM，并以 FP32 累加和输出。

**与 Triton V0 共享完全相同的 legacy-AutoGPTQ 契约**（`qweight[K/8,N]`、
`qzeros[G,N/8]`、`scales[G,N]`、`g_idx[K]`），因此二者可对同一组输入直接
对照。

设计（V0，correctness-first，**尚未使用 tensor-core mma**）：

- gmem 张量用 CuTe 的 `Layout`/`make_tensor` + `make_gmem_ptr` 描述，所有
  索引由 layout 表达、可静态核对。
- 一个 CTA 计算一个 `[BM=64, BN=64]` 输出 tile；X 与反量化后的 weight tile
  暂存于 shared memory；每个线程拥有 4x4 的累加子块，并对自己的元素做完整
  K 规约。
- `BK = 128 = group_size`，使每个 K 步恰好跨过一个 group，简化 scale/zero
  gather。
- 用 CUDA 内建 `__half2float`/`__float2half` 做半精度转换（torch 编译定义
  `__CUDA_NO_HALF_CONVERSIONS__`，禁用 `static_cast` 路径）。

当前限制：FP16 activation/scale；`K % 128 == 0`、`N % 64 == 0`；无
autotune，固定 tile；V0 用朴素累加（无 mma）。

## 环境与测量方法

- GPU: NVIDIA A800 80GB PCIe, compute capability 8.0
- NVIDIA driver: 590.48.01
- PyTorch: 2.6.0+cu124
- CUDA runtime reported by PyTorch: 12.4
- nvcc: 12.4 (`V12.4.131`)
- CUTLASS/CuTe: v4.6.2，头文件在 `/root/CUTLASS/include`（由
  `$CUTLASS_HOME` 解析）
- 编译方式：`torch.utils.cpp_extension` JIT；两个独立编译单元：
  `cutlass_w4a16.cu`（CuTe/CUDA）与 `cutlass_w4a16_wrapper.cpp`（torch 绑定）
- build flags: `TORCH_CUDA_ARCH_LIST=8.0`, `CUTLASS_W4A16_OPT=3`
- warmup: 20 iterations
- samples: 100 CUDA Event measurements
- dtype: FP16
- group size: 128
- benchmark commit base: `95a08af952651a9969fd3dcf6b84d1885980a1fb`
- benchmark worktree: dirty（CuTe note 与结果 JSON 尚未提交）
- bench harness：9 项单元测试、`--list-cases`、`--help` 和 GPU smoke 均通过；
  `cutlass` phase 按 fused GEMM 统计 throughput/tflops，BF16 被明确拒绝

复现（编译 + 单测，GPU 机器）：

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
CUTLASS_W4A16_OPT=3 \
OMP_NUM_THREADS=1 \
/root/autodl-tmp/venvs/qwen-vllm/bin/python -B \
benchmarks/kernel_bench/bench_w4a16.py \
  --case q_proj expert_down \
  --m 1 4 16 \
  --dtype float16 \
  --phase end_to_end triton cutlass \
  --warmup-iters 20 --bench-iters 100 \
  --json-out docs/kernel_notes/results/w4a16_cutlass_v0_a800.json
```

正确性单测：

```bash
OMP_NUM_THREADS=1 \
  /root/autodl-tmp/venvs/qwen-vllm/bin/python -B \
  -m unittest tests.kernels.test_cutlass_w4a16 -v
```

## 正确性

CuTe 输出与 `w4a16_linear_reference`（FP32 oracle）对齐，使用
`rtol=2e-2, atol=2e-2`。测试覆盖小 shape、矩形 shape、真实 Qwen3
projection shape、非单调 `g_idx`，并确认非 64 对齐的 N 会被安全拒绝。

| Shape `[M,K,N]` | max abs error | mean abs error |
|---|---:|---:|
| `[1,128,128]` | 0.000496 | 0.000062 |
| `[4,256,384]` | 0.001296 | 0.000174 |
| `[16,256,128]` | 0.001153 | 0.000179 |
| `[1,768,2048]` | 0.001634 | 0.000314 |
| `[1,2048,4096]` | 0.002660 | 0.000522 |
| `[4,2048,768]` | 0.003190 | 0.000523 |

## A800 latency

下表使用同一进程、同一输入和相同采样设置下的 P50。`CuTe / Triton` 大于
1 表示 CuTe 更慢。原始结构化结果保存在
`docs/kernel_notes/results/w4a16_cutlass_v0_a800.json`。

| Case | M | PyTorch E2E (ms) | Triton V0 (ms) | CuTe V0 (ms) | CuTe / Triton |
|---|---:|---:|---:|---:|---:|
| q_proj `[2048,4096]` | 1 | 0.637952 | 0.231424 | 0.310272 | 1.34x |
| q_proj `[2048,4096]` | 4 | 0.638976 | 0.230400 | 0.312320 | 1.36x |
| q_proj `[2048,4096]` | 16 | 0.640000 | 0.232960 | 0.317440 | 1.36x |
| expert_down `[768,2048]` | 1 | 0.270336 | 0.124928 | 0.123904 | 0.99x |
| expert_down `[768,2048]` | 4 | 0.269312 | 0.124928 | 0.124928 | 1.00x |
| expert_down `[768,2048]` | 16 | 0.281600 | 0.124928 | 0.125952 | 1.01x |

## 当前解释与下一步

V0 的定位是 correctness-first 的 CuTe 对照实现，不是性能优化版。实测结果表明：

- q_proj 上 CuTe P50 比 Triton 高 34%–36%，与 CuTe V0 未使用 tensor-core
  MMA、每线程执行标量 FP32 累加的源码结构一致。
- expert_down 上 CuTe/Triton P50 比值为 0.99–1.01，本轮采样无法证明两者存在
  稳定差异；二者均显著快于物化权重的 PyTorch end-to-end baseline。
- CuTe 的 M=1/4/16 延迟基本不变，因为 `BLOCK_M=64` 使这些 small-M case 都
  执行一个完整 M tile，当前实现存在明显的无效行计算。
- 工程上已确认 CuTe v4.6.2 的 `make_tensor`/`make_gmem_ptr`/
  `make_layout` 动态 layout 在 sm_80 下可正确编译；torch 绑定需用
  `torch/python.h` 且与 CuTe 分编译，以适配受限的编译环境。

下一步：

1. 用 Nsight Compute 采集 achieved occupancy、DRAM throughput、L2 hit rate、
   register count、shared memory、warp stall reasons，据此把 V0 分类为
   memory-bound / compute-bound / launch-bound / dispatch-bound。
2. 做 V1：引入 CuTe `TiledMma`（Ampere
   `m16n8k16`）与 `TiledCopy`（cp.async），替换朴素累加；针对 small-M decode
   专用 tile（当前 `BLOCK_M=64` 对 M=1/4 浪费严重）。
3. 为 N 尾部 tile 添加安全 mask，解除 V0 的 `N % 64 == 0` 限制，并覆盖
   tensor-parallel 后可能出现的局部 `N=96` 等形状。

## bound 分类

> **待 Nsight 数据后填写。** 在采集 achieved occupancy / DRAM throughput /
> L2 hit rate / registers / smem / warp stall 之前，不正式分类。
