# Paged Decode Attention Playground

该目录用于实现和验证 mini-vLLM decode 阶段的 paged GQA attention kernel。

当前入口：

- paged_decode_attention_reference：PyTorch FP32 correctness oracle。
- paged_decode_attention_cutlass：CUTLASS/CuTe FP16 CUDA V1g。

输入契约：

~~~text
query          [B, Hq, D]
key_cache      [num_blocks, block_size, Hkv, D]
value_cache    [num_blocks, block_size, Hkv, D]
block_tables   [B, max_blocks]
context_lens   [B]
output         [B, Hq, D]
~~~

V1g 固定 head_dim=128，要求 Hq 可被 Hkv 整除，使用 FP32 online softmax 和
FP32 value accumulation，最终输出 FP16。最大 context 容量不超过 256 时，
Qwen3 的 GQA ratio=8 且 B * Hkv >= 4 时使用 grouped direct kernel，由一个
8-warp CTA 复用同一 KV head；CTA 数不足或其他 head ratio 沿用 V1a 单
warp/头 kernel。更长 context 按 128 或 256 tokens 做 split-KV，并由第二个 warp
kernel 稳定合并 partial softmax state。Qwen3 GQA ratio=8 的长 context 根据
最大 context 容量和 P256 CTA 数自适应选择 128 或 256-token partition；其他
head ratio 保守使用 P256。长 context 在 partition CTA 数足够时，
也由一个 8-warp CTA 处理共享 KV head 的 8 个 query heads。K/V 按 32-token
tile 通过 128-bit CuTe cp.async 搬入 shared memory，paged block metadata
每 tile 只计算一次；其他 head ratio 或低并行度 workload 回退到通用 one-warp
partition。它支持随机非连续 block table、共享 prefix block，以及 block_size
16 和当前引擎使用的 block_size 256。当前 cp.async 是单级流水，尚未将下一
tile 的拷贝与当前 tile 计算重叠，也尚未使用 tensor-core MMA。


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

运行 FlashAttention 与当前 CuTe kernel 的独立 microbenchmark：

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
