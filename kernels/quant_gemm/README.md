# W4A16 / GPTQ Quantized GEMM Playground

该目录保存 Qwen3 GPTQ INT4 Linear 的 correctness reference，后续 Triton/CUDA
kernel 必须与这里的输出对齐。

当前入口：

- `dequantize_gptq_reference`：将 legacy GPTQ packed INT4 权重反量化为
  FP32 `[K, N]`。
- `w4a16_linear_reference`：计算 FP16/BF16 activation 与反量化权重的
  FP32 Linear oracle。
- `w4a16_gptq_triton`：首个 correctness-first Triton kernel，在一个
  kernel 内完成 INT4 解包、group-wise 反量化和 GEMM，不物化完整权重。

- `w4a16_gptq_cutlass`：使用 CUTLASS/CuTe layout 的 correctness-first CUDA
  kernel；V0 支持 FP16、`K % 128 == 0` 和 `N % 64 == 0`，尚未使用
  tensor-core MMA。
reference 会完整物化 FP32 权重，只用于正确性验证，不代表 fused W4A16
kernel 的性能。

运行 Triton CUDA 正确性测试：

```bash
OMP_NUM_THREADS=1 \
/root/autodl-tmp/venvs/qwen-vllm/bin/python -B \

运行 CuTe CUDA 正确性测试：

```bash
CUTLASS_HOME=/root/CUTLASS \
OMP_NUM_THREADS=1 \
/root/autodl-tmp/venvs/qwen-vllm/bin/python -B \
  -m unittest tests.kernels.test_cutlass_w4a16 -v
```
  -m unittest tests.kernels.test_triton_w4a16 -v
```

运行 CPU 单元测试：

```bash
/usr/bin/python3 -m unittest discover \
  -s tests/kernels \
  -p 'test_gptq_reference.py' \
  -v
```

真实 checkpoint smoke：

```bash
/usr/bin/python3 scripts/smoke_qwen3_w4a16_reference.py \
  --model /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --tensor-prefix model.layers.0.self_attn.q_proj
```

当前机器若 `/usr/bin/python3` 未安装项目依赖，应先按项目约定补齐环境；
不要把语法检查误报成 PyTorch correctness 已通过。
