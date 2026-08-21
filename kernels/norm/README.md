# RMSNorm Kernel Playground

该目录用于 Qwen3 Decoder Block 的 RMSNorm 与 residual-add 融合实验。

当前固定两个真实形状：

- hidden RMSNorm：`H=2048`，用于每层 input/post-attention norm。
- Q/K RMSNorm：`H=128`，用于 Qwen3 attention 的 per-head norm。

数值契约：

- 输入、weight 和输出使用相同 FP16/BF16 dtype。
- residual add、平方和与 reciprocal RMS 使用 FP32。
- fused 路径同时返回原 dtype residual sum 和 normalized output。
- `eps` 必须是有限正数，Qwen3 默认值为 `1e-6`。

当前入口：

- `rms_norm_reference`：不带 residual 的可读 PyTorch oracle。
- `add_rms_norm_reference`：与现有 Decoder Layer 一致的 residual-add +
  RMSNorm oracle。
- `cutlass_rms_norm`：FP16、`H=128/2048` 的单 CTA-per-row CuTe CUDA V0。
- `cutlass_add_rms_norm`：一次完成 FP32 residual add、RMS reduction、原 dtype
  residual 与 normalized 双输出的融合 V0。
- `benchmarks/kernel_bench/bench_rms_norm.py`：PyTorch/compiled/CuTe CUDA
  benchmark，支持 `--json-out` 和无需 GPU 的 `--list-cases`。

引擎默认保持 `rms_norm_backend="torch"`。显式设置为 `"cutlass"` 后，只有
FP16 且模型内所有 RMSNorm 宽度均为 128/2048 时启用；否则整体回退并警告原因。
非连续 Q/K view 会在进入 V0 前显式 materialize 为连续 tensor。

运行 CPU reference tests：

```bash
/root/miniconda3/bin/python -m unittest \
  tests.kernels.test_rms_norm_reference \
  tests.kernels.test_cutlass_rms_norm -v
```

列出 benchmark cases：

```bash
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_rms_norm.py --list-cases
```

运行 V0 与 `torch.compile` 的 A800 对比：

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_rms_norm.py \
  --phase compiled_rms compiled_add_rms cutlass_rms cutlass_add_rms \
  --warmup-iters 50 \
  --bench-iters 200 \
  --json-out docs/kernel_notes/results/rms_norm_backend_a800.json
```

实现与实测分析见 `docs/kernel_notes/rms_norm_backend_integration.md`。
