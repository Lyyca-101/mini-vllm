# Q/K RMSNorm + RoPE Experimental Backend Integration

## 接入范围

`Config` 和 `bench.py` 新增显式 `qk_norm_rope_backend` 选项，取值为
`torch|cutlass`，默认保持 `torch`。程序化入口：

```python
llm = LLM(model_path, qk_norm_rope_backend="cutlass")
```

benchmark CLI：

```bash
/root/miniconda3/bin/python -B bench.py \
  --model /path/to/supported-fp16-qwen3 \
  --qk-norm-rope-backend cutlass
```

`ModelRunner` 在模型构造后统一配置全部 `Qwen3Attention` module。CuTe V0
仅支持：

- FP16；
- 本地 `Hq=32,Hkv=4,D=128`；
- `qkv_bias=False`。

任一 attention 层不满足契约时，整模型回退到 torch 并报告具体原因。LLaMA 或
其他没有 `Qwen3Attention` 的模型也会回退。该 backend 与
`rms_norm_backend` 独立：启用融合 backend 后，Q/K norm module 被融合路径绕过，
其他 hidden RMSNorm 仍由 `rms_norm_backend` 决定。

模型路径使用初始化时已解析契约的内部 launch，避免公开 API 的 position 内容
校验造成同步，也让 CUDA Graph capture/replay 可用。C++ wrapper 仍检查 shape、
dtype、device、head 内连续 stride、weight/cache layout 和 `eps`。

## 验证

以下 55 项相关测试通过：

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B -m unittest \
  tests.test_qk_norm_rope_backend \
  tests.test_rms_norm_backend \
  tests.test_decode_attention_backend \
  tests.kernels.test_qk_norm_rope_reference \
  tests.kernels.test_bench_qk_norm_rope \
  tests.kernels.test_cutlass_qk_norm_rope -v
```

覆盖 backend 解析、非法配置、模型级统一回退、正式 Qwen3Attention 路由、真实
QKV split view、reference 精度，以及 CUDA Graph capture 后更换 QKV 与
positions 再 replay。CUDA Graph 已通过，因此该 backend 不要求
`enforce_eager=True`。

## A800 模型路径开销

- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- base commit：`bc2c534`
- worktree：dirty（本次接入尚未提交）
- warmup：50
- samples：200 CUDA Event measurements

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_qk_norm_rope.py \
  --tokens 1 4 16 128 512 2048 \
  --phase cutlass_fused cutlass_backend \
  --warmup-iters 50 \
  --bench-iters 200 \
  --json-out docs/kernel_notes/results/qk_norm_rope_backend_a800.json
```

单位为 ms，表中使用 P50：

| T | bare fused V0 | Qwen3Attention backend | 增量 |
| ---: | ---: | ---: | ---: |
| 1 | 0.021504 | 0.024576 | 3.072 us |
| 4 | 0.021504 | 0.024576 | 3.072 us |
| 16 | 0.021504 | 0.024576 | 3.072 us |
| 128 | 0.021504 | 0.024576 | 3.072 us |
| 512 | 0.030720 | 0.033792 | 3.072 us |
| 2048 | 0.104448 | 0.107520 | 3.072 us |

正式模型分发固定增加约 3.072 us；`T<=128` 仍保持 0.024576 ms P50。精度
与裸 kernel 相同，全部 shape 最大绝对误差不超过 `0.00390625`。原始结果保存
在 `docs/kernel_notes/results/qk_norm_rope_backend_a800.json`。

## 端到端状态

当前机器唯一模型权重是
`/opt/models/Qwen3-30B-A3B-GPTQ-Int4`，其 `model_type=qwen3_moe`，而
mini-vLLM 当前只注册 dense `qwen3` 和 `llama`，也没有该 GPTQ MoE loader。
因此本轮没有伪称运行完整模型 A/B。

拿到满足本地 `Hq=32,Hkv=4,D=128` 的 FP16 dense Qwen3 checkpoint 后，应在
同一 workload 下比较 `torch|cutlass` 的 prefill、decode step P50、TPOT、吞吐
和最终 token 序列。其他模型继续使用明确回退。
