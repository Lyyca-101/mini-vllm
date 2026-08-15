# Qwen3-MoE dispatch/combine baseline

## 范围

本阶段固定 Qwen3-30B-A3B 的 routing shape：

- hidden size：2048
- experts：128
- top-k：8
- tokens：128、512、2048、4096
- routing：uniform、skewed
- activation：FP16
- router weights：FP32，按 token 归一化

PyTorch reference 将 token-route assignments 按 expert id 稳定分组，并生成
expert offsets、token/route indices 和 route positions。combine 使用
route positions 将 expert outputs 映射回原 token，以 FP32 做 top-k 加权求和。

## 环境

- benchmark commit base：84663b0
- benchmark worktree：dirty（MoE reference、tests 和本 note 尚未提交）
- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- warmup：5
- samples：20 CUDA Event measurements

## 初始 A800 结果

下表是 PyTorch correctness reference 的 P50，不是 kernel-only baseline。时间包含
reference 输入校验、tensor allocation、argsort/gather 等完整 Python 调用路径。

| Tokens | Routing | Dispatch P50 (ms) | Combine P50 (ms) | Hot expert fraction | Max round-trip error |
|---:|---|---:|---:|---:|---:|
| 128 | uniform | 0.6083 | 0.3062 | 0.1104 | 0.00000048 |
| 128 | skewed | 0.6047 | 0.3062 | 0.7656 | 0.00000048 |
| 512 | uniform | 0.6482 | 0.4884 | 0.0981 | 0.00000072 |
| 512 | skewed | 0.6559 | 0.5243 | 0.7524 | 0.00000072 |
| 2048 | uniform | 0.9759 | 1.1786 | 0.1052 | 0.00000072 |
| 2048 | skewed | 0.9789 | 1.1766 | 0.7587 | 0.00000072 |
| 4096 | uniform | 1.4356 | 2.0419 | 0.1015 | 0.00000072 |
| 4096 | skewed | 1.4367 | 2.0383 | 0.7578 | 0.00000072 |

uniform/skewed 在该 reference 中延迟接近，说明当前 PyTorch 路径主要取决于
assignment 数和 hidden copy/gather 规模，而不是 expert histogram 的平衡程度。
正式 CUDA kernel 仍需分别检查热点专家造成的 atomic contention 和 expert-local
token count 方差。

## 首个 CUDA/CuTe kernel 决策

先实现 combine V0：

- 输入为 expert outputs、route positions 和原始 router weights。
- 固定 H=2048、top-k=8、FP16 input/output。
- 一个 CTA 处理一个原 token。
- 每个线程负责若干 hidden elements，直接循环读取 8 个 dispatched rows。
- 使用 FP32 accumulation，最后转换为 FP16。
- 不物化 PyTorch reference 的 [T, 8, 2048] FP32 gather。

选择 combine-first 的依据：

1. T>=2048 时 combine 已超过 dispatch；T=4096 约为 2.04 ms。
2. combine 不需要 histogram、prefix sum 或全局原子，能先固定 route_positions
   契约和数值边界。
3. dispatch V0 随后拆成 histogram、128-element prefix sum 和 scatter，分别
   测量，避免把 atomic contention 与 8 倍 hidden copy 混为一个结论。

combine V0、stable dispatch V0、CUDA correctness tests 和结构化 microbenchmark
均已完成。上表保留为早期完整 Python 调用路径记录，不应用于计算 kernel
speedup；正式 kernel-only 对比见 `moe_combine_cutlass_v0.md`、
`moe_dispatch_cutlass_v0.md` 和对应 results JSON。
