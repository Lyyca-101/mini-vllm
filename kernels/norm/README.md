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
- `benchmarks/kernel_bench/bench_rms_norm.py`：CUDA baseline benchmark，支持
  `--json-out` 和无需 GPU 的 `--list-cases`。

运行 CPU reference tests：

```bash
/root/miniconda3/bin/python -m unittest \
  tests.kernels.test_rms_norm_reference -v
```

列出 benchmark cases：

```bash
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_rms_norm.py --list-cases
```

下一阶段使用单 CTA-per-row 的 CUDA/CuTe kernel，在一次 hidden-state 读取中完成
residual add、FP32 reduction、归一化和双输出写回。
