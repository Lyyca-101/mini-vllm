# W4A16 Kernel Microbenchmark

该目录保存 W4A16 / GPTQ kernel 的独立 CUDA microbenchmark。当前脚本支持
PyTorch baseline、Triton fused kernel 和 CuTe fused kernel，并让它们复用
相同 case、计时方法和结构化输出格式。

真实 Qwen3 shape：

| case | K | N |
| --- | ---: | ---: |
| `q_proj` | 2048 | 4096 |
| `kv_proj` | 2048 | 512 |
| `o_proj` | 4096 | 2048 |
| `expert_gate_up` | 2048 | 768 |
| `expert_down` | 768 | 2048 |

三个计时阶段：

- `dequant`：packed INT4 解包、legacy zero-point 解码、FP32 反量化，再转换成
  activation dtype。
- `matmul`：使用预先反量化好的 A16 权重，只测 A16 GEMM。
- `end_to_end`：每次重新反量化、转换权重，然后执行 A16 GEMM。
- `triton`：融合 INT4 解包、group-wise 反量化和 GEMM 的 Triton kernel。
- `cutlass`：融合 INT4 解包、group-wise 反量化和 GEMM 的 CuTe CUDA kernel；
  V0 要求 FP16、`K % 128 == 0` 和 `N % 64 == 0`。

列出 case 不需要 GPU：

```bash
/usr/bin/python3 benchmarks/kernel_bench/bench_w4a16.py --list-cases
```

运行单个 decode case：

```bash
/usr/bin/python3 benchmarks/kernel_bench/bench_w4a16.py \
  --case q_proj \
  --m 1 4 \
  --dtype float16 \
  --warmup-iters 10 \
  --bench-iters 50 \
  --json-out /tmp/w4a16_q_proj.json
```

运行完整 baseline：

```bash
/usr/bin/python3 benchmarks/kernel_bench/bench_w4a16.py \
  --case all \
  --m 1 4 16 64 256 \
  --dtype float16 bfloat16 \
  --phase dequant matmul end_to_end \
  --json-out /tmp/w4a16_baseline.json
```

同台运行 PyTorch、Triton 和 CuTe：

```bash
CUTLASS_HOME=/root/CUTLASS \
OMP_NUM_THREADS=1 \
/root/autodl-tmp/venvs/qwen-vllm/bin/python -B \
  benchmarks/kernel_bench/bench_w4a16.py \
  --case q_proj expert_down \
  --m 1 4 16 \
  --dtype float16 \
  --phase end_to_end triton cutlass \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out /tmp/w4a16_fused.json

脚本要求 CUDA；无 GPU 时会以非零状态退出，不会生成伪造的性能数据。
`bandwidth_gb_per_s` 当前输出 `null`，因为尚未为每个阶段定义可复查的实际流量
模型。
