# Paged Decode Attention Playground

该目录用于实现和验证 mini-vLLM decode 阶段的 paged GQA attention kernel。

当前入口：

- paged_decode_attention_reference：PyTorch FP32 correctness oracle。
- paged_decode_attention_cutlass：CUTLASS/CuTe FP16 CUDA V0。

输入契约：

~~~text
query          [B, Hq, D]
key_cache      [num_blocks, block_size, Hkv, D]
value_cache    [num_blocks, block_size, Hkv, D]
block_tables   [B, max_blocks]
context_lens   [B]
output         [B, Hq, D]
~~~

V0 固定 head_dim=128，要求 Hq 可被 Hkv 整除，使用 FP32 online softmax 和
FP32 value accumulation，最终输出 FP16。它支持随机非连续 block table、
共享 prefix block，以及 block_size 16 和当前引擎使用的 block_size 256。
V0 是 correctness-first 实现，尚未使用 tensor-core MMA。

运行 PyTorch reference 测试：

~~~bash
OMP_NUM_THREADS=1 \
/root/autodl-tmp/venvs/qwen-vllm/bin/python -B \
  -m unittest tests.kernels.test_paged_decode_reference -v
~~~

运行 CuTe CUDA 正确性测试：

~~~bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
CUTLASS_PAGED_ATTN_OPT=3 \
OMP_NUM_THREADS=1 \
/root/autodl-tmp/venvs/qwen-vllm/bin/python -B \
  -m unittest tests.kernels.test_cutlass_paged_decode -v
~~~

运行 FlashAttention 与 CuTe V0 的独立 microbenchmark：

~~~bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_paged_decode_attention.py \
  --batch 1 4 8 16 32 \
  --context-len 128 512 2048 4096 8192 \
  --block-size 256 \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out /tmp/paged_decode_attention.json
~~~
