# Paged KV Cache Write CuTe V0

## 目标与输入契约

该算子替换 `nanovllm.layers.attention.store_kvcache` 的 Triton 实现，只负责
把当前 step 的 K/V 原地写入 paged cache。V0 固定 Qwen3 的 FP16
`Hkv=4,D=128`：

~~~text
key             [T, 4, 128], token stride 512（Q/K RMSNorm + RoPE 后连续）
value           [T, 4, 128], token stride 5120（QKV projection split view）
key/value_cache [blocks, block_size, 4, 128], contiguous
slot_mapping    [T], int32, random unique flattened slots; -1 means skip
~~~

公开 Python API 会检查 shape、dtype、device、16-byte alignment、slot 范围和
重复 slot。benchmark 使用已验证输入的内部 launch，避免把 Python 检查及 GPU
同步计入 kernel latency。

## 实现

CuTe V0 使用一个 64-thread CTA 处理一个 token。每个线程分别从 K、V 读取一个
128-bit vector，并写入 `slot_mapping[token]` 指向的连续 cache row。一次 launch
同时完成 K/V 写入；`slot == -1` 的 CTA 直接退出。

选择 64 threads 的原因是每行有 512 个 FP16 元素，每线程处理 8 个元素正好由
两个 warp 覆盖，且实际 Qwen3 key/value stride 和 cache row 都保持 16-byte
alignment。

## 正确性

测试覆盖：

- decode `T=1`；
- 非 2 次幂 `T=7`、随机非连续 slot 和 `-1` 跳过；
- prefill `T=32`；
- FP16、slot dtype/capacity/唯一性和 CPU 输入错误；
- key stride 512 与 value stride 5120 的真实布局。

所有有效 case 与 PyTorch reference 逐元素完全一致，K/V cache 的最大和平均绝对
误差均为 0。

## A800 测量

硬件与软件：NVIDIA A800 80GB PCIe、PyTorch 2.5.1+cu124、CUDA 12.4。
每个 case 使用 50 次 warmup、200 次 CUDA Event 测量。下表来自同一轮
Triton/CuTe A/B 的 P50：

| T | Triton P50 (ms) | CuTe V0 P50 (ms) | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.031744 | 0.016384 | 1.94x |
| 4 | 0.030720 | 0.016384 | 1.88x |
| 16 | 0.030720 | 0.015360 | 2.00x |
| 128 | 0.041984 | 0.015360 | 2.73x |
| 512 | 0.030720 | 0.015360 | 2.00x |
| 2048 | 0.030720 | 0.015360 | 2.00x |

`T=128` 的 Triton 分布发生瞬时抖动（P90 0.130253 ms），因此 2.73x 不应视为
稳定的 shape 特有收益；其余 shape 表明稳定收益约为 1.88--2.00x。

完整结构化结果：

- `results/kv_cache_write_baseline_a800.json`：PyTorch 与原 Triton baseline；
- `results/kv_cache_write_cutlass_v0_a800.json`：同轮 Triton/CuTe V0 A/B。

运行命令：

~~~bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_kv_cache_write.py \
  --tokens 1 4 16 128 512 2048 \
  --phase triton cutlass \
  --warmup-iters 50 \
  --bench-iters 200 \
  --json-out \
    docs/kernel_notes/results/kv_cache_write_cutlass_v0_a800.json
~~~

## 结论与下一步

实测延迟在整个 token grid 上近似固定，且 64-thread 128-bit CuTe kernel 将固定
成本降低约一半，说明当前范围内 launch/调度成本非常重要。平台不能提供 NCU
hardware counters，因此这里不声称已由 DRAM/L2/warp-stall 指标正式确认
launch-bound。

V0 已接到独立的 `kv_cache_write_backend="triton|cutlass"` 实验开关，默认保留
Triton，并通过 Attention 路由和 CUDA graph capture/replay。正式 backend A800 结果
及当前端到端验证边界见 `kv_cache_write_backend_integration.md`。单层 decode 每步
约节省 0.015 ms，但在获得兼容模型权重前不从 microbenchmark 外推端到端百分比。
