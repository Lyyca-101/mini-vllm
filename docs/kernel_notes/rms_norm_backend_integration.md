# RMSNorm Experimental Backend Integration

## 接入范围

`Config` 和 `bench.py` 新增显式 `rms_norm_backend` 选项，取值为
`torch|cutlass`，默认保持 `torch`。程序化入口示例：

```python
llm = LLM(model_path, rms_norm_backend="cutlass")
```

benchmark CLI 使用：

```bash
/root/miniconda3/bin/python bench.py \
  --model /path/to/supported-fp16-model \
  --rms-norm-backend cutlass
```

`ModelRunner` 构造模型后收集全部 `RMSNorm` module。仅当 activation dtype 为
FP16 且所有宽度均属于 `{128, 2048}` 时，整模型切换到 CuTe；BF16 或任意不支持
宽度会让整模型回退到 torch 并报告具体原因。该策略避免同一模型内静默混用 backend。

层路径在 Python 侧完成模型级 contract resolution，实际调用已验证 launch 入口；
C++ wrapper 仍检查 CUDA device、FP16、连续布局、宽度、weight/residual shape 和
`eps`。fused backend 分发位于 `torch.compile` 函数之外，避免 Dynamo 捕获
PyBind extension。来自 QKV `split().view()` 的非连续 Q/K 会先显式
materialize 为连续 tensor，再进入 V0。

## 验证

以下 41 项相关测试全部通过：

```bash
/root/miniconda3/bin/python -m unittest \
  tests.test_rms_norm_backend \
  tests.test_decode_attention_backend \
  tests.kernels.test_bench_rms_norm \
  tests.kernels.test_cutlass_rms_norm -v
```

覆盖：

- backend 解析、非法配置、FP16 支持和 BF16/宽度整体回退。
- 模型内所有 RMSNorm module 的一致配置。
- 普通与 fused 层路径路由。
- H=2048 层路径相对独立 FP32 oracle 的精度和 bitwise residual。
- 真实 Qwen QKV split stride 下的非连续 Q/K materialization 与精度。
- fused CuTe 路径的 CUDA Graph capture/replay。
- 原有 decode attention backend 与 benchmark CLI 回归。

CUDA Graph capture/replay 已通过，因此 RMSNorm CuTe backend 不要求
`enforce_eager=True`。

## A800 层路径性能

- benchmark base commit：`4a0b5fa3773d4ecd84b05284ac75865a21045db6`
- benchmark worktree：dirty（backend 接入、测试、结果和本文档尚未提交）
- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- warmup：50
- samples：200 CUDA Event measurements

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_rms_norm.py \
  --tokens 1 4 16 128 512 2048 \
  --hidden-size 128 2048 \
  --phase compiled_rms compiled_add_rms cutlass_rms cutlass_add_rms \
  --warmup-iters 50 \
  --bench-iters 200 \
  --json-out docs/kernel_notes/results/rms_norm_backend_a800.json
```

CuTe phases 通过正式 `RMSNorm` backend 调用。单位为 ms，加速比为同次运行的
`torch.compile / CuTe backend`。

| Rows | H | compiled RMS | backend RMS | speedup | compiled add+RMS | backend add+RMS | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.060416 | 0.024576 | 2.46x | 0.061440 | 0.026624 | 2.31x |
| 1 | 2048 | 0.060416 | 0.024576 | 2.46x | 0.061440 | 0.027648 | 2.22x |
| 4 | 128 | 0.063488 | 0.024576 | 2.58x | 0.067584 | 0.026624 | 2.54x |
| 4 | 2048 | 0.066560 | 0.024576 | 2.71x | 0.068608 | 0.027648 | 2.48x |
| 16 | 128 | 0.064512 | 0.024576 | 2.62x | 0.067584 | 0.026624 | 2.54x |
| 16 | 2048 | 0.064512 | 0.024576 | 2.62x | 0.067584 | 0.026624 | 2.54x |
| 128 | 128 | 0.063488 | 0.024576 | 2.58x | 0.066560 | 0.026624 | 2.50x |
| 128 | 2048 | 0.063488 | 0.024576 | 2.58x | 0.066560 | 0.026624 | 2.50x |
| 512 | 128 | 0.063488 | 0.024576 | 2.58x | 0.066560 | 0.026624 | 2.50x |
| 512 | 2048 | 0.064512 | 0.024576 | 2.62x | 0.067584 | 0.026624 | 2.54x |
| 2048 | 128 | 0.064512 | 0.024576 | 2.62x | 0.067584 | 0.026624 | 2.54x |
| 2048 | 2048 | 0.064512 | 0.024576 | 2.62x | 0.067584 | 0.036864 | 1.83x |

正式 48 条结果保存在
`docs/kernel_notes/results/rms_norm_backend_a800.json`。CuTe 层路径最大绝对
误差为 `0.00390625`，最大 mean absolute error 为 `4.76837e-7`，fused
residual 输出 bitwise 一致。

与裸 V0 相比，正式层分发和 host 调用使常见 shape 的 P50 增加约 4--5 us，但仍
保留 2 倍左右的稳定优势。最大 fused case 随数据量增大到 `0.036864 ms`。该表
使用连续输入；它不包含真实 Q/K split view 所需的 contiguous copy，因此不对
Q/K 路径宣称相同加速比。

## 端到端状态

当前机器唯一可见权重
`/opt/models/Qwen3-30B-A3B-GPTQ-Int4` 的 `model_type=qwen3_moe`；
mini-vLLM 当前注册表只支持 `qwen3` 和 `llama`，且该项目明确不以完整 MoE
模型加载为近期目标。因此本轮没有伪称运行完整模型端到端 benchmark。

拿到 mini-vLLM 支持的 FP16 dense Qwen3/LLaMA checkpoint 后，应使用完全相同
workload 分别运行 `--rms-norm-backend torch` 和 `cutlass`，比较 prefill、
decode step latency、token throughput 和最终 token 序列。BF16 与其他 hidden
size 在出现真实 workload 前保持显式回退。
