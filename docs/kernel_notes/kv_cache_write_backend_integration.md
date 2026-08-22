# Paged KV Cache Write Backend Integration

## 接入范围

mini-vLLM 现在提供独立实验开关：

~~~text
kv_cache_write_backend="triton|cutlass"
~~~

默认值仍是 `triton`，不会改变现有推理路径。该开关与
`decode_attention_backend` 分离：前者只控制每层 Attention 在计算 attention
前的 paged K/V cache 写入，后者控制 decode attention 本身。

CuTe V0 仅在下列本地 tensor-parallel contract 全部满足时启用：

- dtype 为 FP16；
- local `Hkv=4`；
- `head_dim=128`。

不满足时，整个模型统一回退到 Triton，并在 rank 0 报告原因。有效性判断遍历
模型中的实际 `Attention` module，因此使用 TP 切分后的本地 KV head 数，而不是
Hugging Face config 中的全局 head 数。

## CUDA graph

该 backend 不要求 `enforce_eager=True`。ModelRunner 在 CUDA graph capture 前
显式预加载 JIT extension，避免首次编译发生在 capture 区间内。独立测试完成了：

1. CuTe backend warmup；
2. `torch.cuda.CUDAGraph` capture；
3. 修改静态 K/V 输入和清空 cache；
4. graph replay；
5. 与 PyTorch reference 逐元素比较。

capture/replay 测试通过，K/V cache 最大和平均绝对误差均为 0。

## A800 backend A/B

硬件与软件为 NVIDIA A800 80GB PCIe、PyTorch 2.5.1+cu124、CUDA 12.4。
每个 case 使用 50 次 warmup、200 次 CUDA Event 测量。两条路径均通过正式
`store_kvcache` 分发接口：

| T | Triton P50 (ms) | CuTe backend P50 (ms) | speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.032768 | 0.016384 | 2.00x |
| 4 | 0.030720 | 0.016384 | 1.88x |
| 16 | 0.030720 | 0.016384 | 1.88x |
| 128 | 0.030720 | 0.016384 | 1.88x |
| 512 | 0.031744 | 0.016384 | 1.94x |
| 2048 | 0.030720 | 0.016384 | 1.88x |

正式 backend 保留了内部 CuTe launch 的稳定收益，没有观察到层级分发造成的
可见性能损失。完整结果保存于
`results/kv_cache_write_backend_a800.json`。

运行命令：

~~~bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_kv_cache_write.py \
  --tokens 1 4 16 128 512 2048 \
  --phase triton cutlass_backend \
  --warmup-iters 50 \
  --bench-iters 200 \
  --json-out \
    docs/kernel_notes/results/kv_cache_write_backend_a800.json
~~~

## 端到端验证边界

当前平台唯一模型权重是
`/opt/models/Qwen3-30B-A3B-GPTQ-Int4`。该 checkpoint 是
`qwen3_moe + GPTQ`，而当前 mini-vLLM 尚无对应 MoE 模型定义和 GPTQ loader，
不能经过本 backend。因此本次没有报告 TPOT、decode-step 或 output tokens/s 的
端到端提升，也不从单 kernel 结果外推百分比。

获得 mini-vLLM 可加载、且本地 `Hkv=4,D=128` 的 dense FP16 Qwen3/LLaMA
checkpoint 后，可使用以下方式做相同 workload 的 A/B：

~~~bash
/root/miniconda3/bin/python -B bench.py \
  --model <MODEL_PATH> \
  --kv-cache-write-backend triton \
  --num-seqs 32 --input-len 512 --output-len 128 \
  --no-mixed-batch \
  --json-out /tmp/kv_write_triton.json

CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
/root/miniconda3/bin/python -B bench.py \
  --model <MODEL_PATH> \
  --kv-cache-write-backend cutlass \
  --num-seqs 32 --input-len 512 --output-len 128 \
  --no-mixed-batch \
  --json-out /tmp/kv_write_cutlass.json
~~~

主要比较 decode step P50、TPOT 和 output tokens/s，同时检查结果中的 requested
与 effective backend，避免把自动回退误认为 CuTe 测量。
