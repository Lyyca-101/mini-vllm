# MoE Grouped W4A16 Down Projection V0

## 目标与契约

该版本补齐 Qwen3-30B-A3B-GPTQ-Int4 expert MLP 的 down projection：

~~~text
hidden_states  [assignments, 768]   FP16, stable expert grouping
qweight        [128, 96, 2048]      INT32, legacy GPTQ INT4 packed along K
qzeros         [128, 6, 256]        INT32, legacy GPTQ zero packed along N
scales         [128, 6, 2048]       FP16
g_idx          [128, 768]           canonical INT32, desc_act=false
output         [assignments, 2048]  FP32
group_size     128
~~~

CUDA 实现复用 gate/up V2 的 GPU tile-prefix scheduler、在线 INT4
unpack/dequant、单 stage cp.async activation load 和 SM80 tensor-core MMA。
K/N 作为编译期模板参数，分别实例化 gate/up 的 2048x768 与 down 的
768x2048，不引入运行时 shape 分支。

## 正确性

CUDA 单测覆盖两个 active experts、空 experts、非完整 row tile 和
M_e=65 边界。与逐 expert FP32 dequant-matmul oracle 对比：

| projection | max abs error | mean abs error |
| --- | ---: | ---: |
| down K=768,N=2048 | 0.002506 | 0.000322 |
| gate/up regression K=2048,N=768 | 0.003577 | 0.000524 |

命令：

~~~bash
CUTLASS_HOME=/root/CUTLASS +TORCH_CUDA_ARCH_LIST=8.0 +/root/miniconda3/bin/python -B +  -m unittest tests.kernels.test_cutlass_grouped_w4a16 -v
~~~

## A800 性能基线

- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- 基础 commit：6b7306dcc90d50f546ba8fa82edbb8396fa4204d
- 工作区：dirty，包含本 note 对应的 Down V0 实现
- warmup：20
- iterations：100
- routing：uniform 与 skewed
- 计时：CUDA Event；输入检查、oracle 和首次 JIT 编译不计时

复现命令：

~~~bash
CUTLASS_HOME=/root/CUTLASS +TORCH_CUDA_ARCH_LIST=8.0 +OMP_NUM_THREADS=1 +/root/miniconda3/bin/python -B +  benchmarks/kernel_bench/bench_moe_grouped_w4a16.py +  --projection down +  --warmup-iters 20 +  --bench-iters 100 +  --json-out +    docs/kernel_notes/results/moe_grouped_w4a16_down_v0_a800.json
~~~

下表使用 P50 latency；speedup 为 per-expert / grouped：

| case | per-expert ms | grouped ms | speedup | grouped max error |
| --- | ---: | ---: | ---: | ---: |
| T128 uniform | 18.312704 | 1.116160 | 16.407x | 0.003138 |
| T128 skewed | 16.279552 | 1.013248 | 16.067x | 0.003649 |
| T512 uniform | 19.692545 | 1.124352 | 17.515x | 0.003464 |
| T512 skewed | 18.985985 | 1.401856 | 13.543x | 0.003070 |
| T2048 uniform | 20.261889 | 2.505216 | 8.088x | 0.003524 |
| T2048 skewed | 23.640576 | 2.507776 | 9.427x | 0.003367 |
| T4096 uniform | 24.052736 | 4.414464 | 5.449x | 0.004316 |
| T4096 skewed | 27.267073 | 4.544512 | 6.000x | 0.003596 |

## 结论与下一步

逐 expert baseline 每次调用 113--128 个独立 dense kernels，P50 在 token
数增长 32 倍时仅从约 16--18 ms 增至 24--27 ms；结合 launch 数量，可以将
该 baseline 归类为 launch-bound。单次 grouped 路径消除了主要 launch 开销，
在全部 case 获得 5.45x--17.52x 加速。

平台仍因 ERR_NVGPUCTRPERM 无法取得 NCU 的 DRAM、L2、occupancy 和 warp-stall
计数器，因此 grouped V0 本身暂不正式归类为 memory-bound 或 compute-bound。
下一步应先把 gate/up、SwiGLU 与 down 串成完整 expert-compute benchmark，再根据
端到端占比决定是否继续优化 down tile。
