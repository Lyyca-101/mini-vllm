# Paged Decode Attention Playground

该目录用于实现和验证 mini-vLLM decode 阶段的 paged GQA attention kernel。

当前入口：

- paged_decode_attention_reference：PyTorch FP32 correctness oracle。
- paged_decode_attention_cutlass：CUTLASS/CuTe FP16 CUDA V1g。
- qk_norm_rope_reference：Qwen3 Q/K RMSNorm + rotate-half RoPE correctness
  reference，支持真实 QKV split 的非连续 view。
- cutlass_qk_norm_rope：Qwen3 FP16 融合 Q/K RMSNorm + RoPE CuTe V0。
- kv_cache_write_reference：paged K/V cache 原地写入 correctness reference。
- cutlass_kv_cache_write：Qwen3 FP16、128-bit vectorized CuTe V0。

融合 V0 固定 `Hq=32,Hkv=4,D=128`。输入 Q/K 为 `[T,H,D]`，每个 head
内部必须连续，但 token stride 可以来自原始宽度 5120 的 QKV projection split；
输出 Q/K 均连续。公开 Python API 校验 shape、dtype、device、stride 和 position
范围；benchmark 的内部 launch 仅用于已验证输入。每个 128-thread CTA 处理一个
Q 或 K head row，使用 FP32 RMS reduction、FP16 weight scaling 和 FP32
rotate-half 运算。

模型实验开关为 `qk_norm_rope_backend="torch|cutlass"`，默认 `torch`。CuTe
V0 仅在 FP16、无 QKV bias、本地 `Hq=32,Hkv=4,D=128` 时启用；否则模型级
回退到 torch。接入与 A800 结果见
`docs/kernel_notes/qk_norm_rope_backend_integration.md`。

KV 写入实验开关为 `kv_cache_write_backend="triton|cutlass"`，默认 `triton`。
CuTe V0 仅支持 FP16、本地 `Hkv=4,D=128`，其他 contract 整模型回退 Triton。
ModelRunner 在 CUDA graph capture 前预加载 extension；接入、graph replay 与 A800
结果见 `docs/kernel_notes/kv_cache_write_backend_integration.md`。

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

## mini-vLLM 实验接入

`Config.decode_attention_backend` 和 `bench.py --decode-attention-backend`
提供 `flash`（默认）与 `cutlass` 两种 decode backend。CUTLASS 首版只在
eager 模式启用；prefill 始终保留 FlashAttention，mixed batch 也只替换 decode
子段。当前安全契约为 FP16、head_dim=128、block_size=256 且 Hq 可被 Hkv
整除。不满足时会警告并回退 FlashAttention。

现有 `/opt/models/Qwen3-30B-A3B-GPTQ-Int4` 是 `qwen3_moe` + GPTQ
checkpoint；当前 mini-vLLM 尚无对应 MoE 模型层和 GPTQ loader，不能直接用于
下面的 A/B。upstream vLLM smoke test 也不会经过此实验 backend。

使用相同 eager workload 做端到端 A/B：

~~~bash
/root/miniconda3/bin/python -B bench.py \
  --model <MODEL_PATH> \
  --enforce-eager \
  --decode-attention-backend flash \
  --num-seqs 32 --input-len 512 --output-len 128 \
  --no-mixed-batch \
  --json-out /tmp/paged_decode_e2e_flash.json

CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
CUTLASS_PAGED_ATTN_OPT=3 \
/root/miniconda3/bin/python -B bench.py \
  --model <MODEL_PATH> \
  --enforce-eager \
  --decode-attention-backend cutlass \
  --num-seqs 32 --input-len 512 --output-len 128 \
  --no-mixed-batch \
  --json-out /tmp/paged_decode_e2e_cutlass.json
~~~

结构化结果同时记录 requested/effective backend，以及 decode-only step 的
avg/P50/P90；对比时主要查看 TPOT、output tokens/s 和 decode step P50。
