# Kernel Microbenchmarks

## Paged KV cache write

`bench_kv_cache_write.py` 固定 Qwen3 的 FP16 `Hkv=4,D=128`，使用连续 key、
QKV split stride 5120 的 value、随机唯一 slot 和 block size 256。它比较
PyTorch advanced-index reference、当前 Triton kernel、内部 CuTe launch 与
正式 `cutlass_backend` 分发路径。CuTe V0 使用 64 threads 和 128-bit vector。

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_kv_cache_write.py \
  --phase triton cutlass_backend \
  --warmup-iters 50 --bench-iters 200 \
  --json-out docs/kernel_notes/results/kv_cache_write_backend_a800.json
```

A800 correctness、baseline、CuTe V0 和正式 backend 结果见
`docs/kernel_notes/kv_cache_write_cutlass_v0.md` 与
`docs/kernel_notes/kv_cache_write_backend_integration.md`。

## Q/K RMSNorm + RoPE

`bench_qk_norm_rope.py` 固定 Qwen3 的 `Hq=32,Hkv=4,D=128`，并从宽度为
5120 的 QKV projection 输出切出非连续 Q/K view，覆盖
`T=1,4,16,128,512,2048`。它比较两条未融合路径与融合 V0：

- `compiled`：`torch.compile` RMSNorm + compiled rotate-half RoPE。
- `cutlass_norm`：CuTe RMSNorm（包含 Q/K materialize）+ compiled RoPE。
- `cutlass_fused`：直接读取 QKV split stride、单 kernel 完成 Q/K RMSNorm 与
  rotate-half RoPE 的 CuTe FP16 V0。
- `cutlass_backend`：通过正式 `Qwen3Attention.apply_qk_norm_rope` 分发到
  CuTe V0。

输入生成、首次编译和 reference correctness comparison 均在计时区间外：

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_qk_norm_rope.py \
  --phase cutlass_fused cutlass_backend \
  --warmup-iters 50 \
  --bench-iters 200 \
  --json-out docs/kernel_notes/results/qk_norm_rope_backend_a800.json
```

`bandwidth_gb_per_s` 和 `tflops` 保持 `null`。A800 结果和结论记录在
`docs/kernel_notes/qk_norm_rope_cutlass_v0.md` 和
`docs/kernel_notes/qk_norm_rope_backend_integration.md`。

## RMSNorm

`bench_rms_norm.py` 固定 Qwen3 的两类真实宽度：hidden RMSNorm 使用
`H=2048`，Q/K RMSNorm 使用 `H=128`。默认覆盖
`T=1,4,16,128,512,2048` 和 FP16。

六个 phase：

- `rms`：FP32 reduction 的 PyTorch RMSNorm reference。
- `add_rms`：FP32 residual add、RMS reduction、原 dtype residual 与 normalized
  双输出。
- `compiled_rms`：当前 `nanovllm.layers.layernorm.RMSNorm` 的
  `torch.compile` 路径。
- `compiled_add_rms`：当前 Decoder Layer 使用的 compiled fused residual-add +
  RMSNorm 路径。
- `cutlass_rms`：FP16、`H=128/2048` 的单 CTA-per-row CuTe CUDA V0。
- `cutlass_add_rms`：融合 residual-add、FP32 reduction、归一化和双输出的
  CuTe CUDA V0。

输入生成、首次编译、独立 oracle 和 correctness comparison 均在计时区间外；
CUDA Event 区间包含所选路径的 kernel launch 和输出 allocation。

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_rms_norm.py \
  --warmup-iters 50 \
  --bench-iters 200 \
  --json-out docs/kernel_notes/results/rms_norm_pytorch_a800.json
```

`bandwidth_gb_per_s` 和 `tflops` 保持 `null`：baseline 由多个 PyTorch kernel
组成，且当前平台无法取得 NCU hardware counters，不用理论字节数冒充实测带宽。
baseline 记录在 `docs/kernel_notes/rms_norm_pytorch_baseline.md`。

CuTe phases 通过正式 `nanovllm.layers.layernorm.RMSNorm` backend 路径运行：

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_rms_norm.py \
  --phase compiled_rms compiled_add_rms cutlass_rms cutlass_add_rms \
  --warmup-iters 50 \
  --bench-iters 200 \
  --json-out docs/kernel_notes/results/rms_norm_backend_a800.json
```

V0 当前只支持 FP16 和 `H=128/2048`。层接入结果记录在
`docs/kernel_notes/rms_norm_backend_integration.md`。

## W4A16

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

```

脚本要求 CUDA；无 GPU 时会以非零状态退出，不会生成伪造的性能数据。
`bandwidth_gb_per_s` 当前输出 `null`，因为尚未为每个阶段定义可复查的实际流量
模型。

## Paged decode attention

`bench_paged_decode_attention.py` 比较引擎当前使用的
`flash_attn_with_kvcache` 和当前 CuTe kernel。默认 workload 固定为 Qwen3 的
`Hq=32`、`Hkv=4`、`D=128`、FP16，并覆盖：

- batch：1、4、8、16、32
- context length：128、512、2048、4096、8192
- block size：256

每个 case 使用随机非连续 block table；计时前先比较两个 kernel 的输出。
CuTe 的 CUDA Event 区间只包含已验证的 kernel launch，不包含公开接口的输入
检查、dtype 转换或同步。

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_paged_decode_attention.py \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out /tmp/paged_decode_attention.json
```

`bandwidth_gb_per_s` 输出 `null`；当前不对 paged KV cache 的实际 DRAM
流量作未经 profiling 验证的假设。脚本会记录近似 attention TFLOPS 和
batch token throughput。

## MoE dispatch and combine

`bench_moe_dispatch.py` 固定 Qwen3-30B-A3B 的 `H=2048`、128 experts、top-k=8
和 FP16 activation，覆盖 128、512、2048、4096 tokens，以及 uniform/skewed
routing。三个独立阶段为：

- `dispatch`：已校验输入上的 PyTorch stable-sort dispatch reference。
- `combine`：已校验输入上的 PyTorch gather + FP32 sum reference。
- `cutlass_histogram`：CuTe dispatch V1 的 per-block expert counts。
- `cutlass_prefix`：expert/block offsets scan。
- `cutlass_scatter`：stable metadata + vectorized hidden-state scatter。
- `cutlass_dispatch`：上述三个阶段的完整公开输出。
- `cutlass_combine`：CuTe combine V0 的单次扩展调用。

输入校验、正确性比较和首次 JIT 编译均在 CUDA Event 计时区间外。运行完整
A800 baseline（56 条结构化结果）：

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_dispatch.py \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_dispatch_v1_a800.json
```

`bandwidth_gb_per_s` 保持 `null`；在无法取得 NCU 硬件计数器时，不用理论输入
字节数冒充实际 DRAM 流量。

## MoE Router → Dispatch

`bench_moe_router_dispatch.py` 固定 Qwen3-30B-A3B 的
`H=2048,E=128,top-k=8` 和 FP16，覆盖 1、4、16、128、512、2048、4096
tokens。四个阶段为：

- `pytorch`：PyTorch Router 加 stable-sort dispatch reference。
- `router`：CUTLASS Router V1。
- `dispatch`：预先生成 routing 上的 CuTe dispatch V1，权重保持 FP16。
- `full`：Router V1 直接连接 dispatch V1。

每个 case 在计时前验证 Router logits、top-k 和 route weights，并要求 dispatch
hidden、weights 与全部 metadata 和基于实际 Router 输出的 reference 一致。

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B benchmarks/kernel_bench/bench_moe_router_dispatch.py --warmup-iters 20 --bench-iters 100 --json-out docs/kernel_notes/results/moe_router_dispatch_v1_a800.json
```

## MoE grouped GEMM

`bench_moe_grouped_gemm.py` 使用 dispatch 后的动态 `M_e`，比较：

- `per_expert`：128-expert PyTorch GEMM loop + concatenate。
- `cutlass`：一个 SM80 CUTLASS GroupedGemm launch，外加 GPU metadata kernel。

固定单个真实 expert projection：`K=2048, N=768`、128 experts、top-k=8、
FP16 input/weight/output。uniform/skewed 使用相同总 assignments，但 expert token
分布不同。

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_grouped_gemm.py \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_grouped_gemm_v0_a800.json
```

权重只生成一次并由所有 case 复用。输入校验、reference comparison 和首次 JIT
编译不计时；输出 allocation、GPU metadata construction 和 grouped kernel launch
计入 CUTLASS 时间。`throughput_tokens_per_s` 使用原 token 数，额外记录
`throughput_assignments_per_s`。

## MoE grouped W4A16

`bench_moe_grouped_w4a16.py` 复用相同的 Qwen3 routing grid 和 dynamic
`M_e`，使用真实 legacy GPTQ expert-major 权重布局，比较：

- `per_expert`：逐 active expert 调用已验证的 dense CuTe W4A16 kernel，
  最后 concatenate。
- `grouped`：GPU tile-prefix metadata 加一次 grouped W4A16 主 kernel launch。

`--projection gate_up` 固定 `K=2048,N=768`；`--projection down` 固定
`K=768,N=2048`。两者均使用
`E=128,group_size=128,top-k=8`。当前 grouped gate/up V3 和 down V1 使用
`BlockM=64,BlockN=128,BlockK=128`。correctness comparison、输入校验和首次
JIT 编译均在计时区间外；输出 allocation 和实际 kernel launch 保留在计时区间内。

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_grouped_w4a16.py \
  --warmup-iters 20 \
  --bench-iters 100 \
  --projection down \
  --json-out docs/kernel_notes/results/moe_grouped_w4a16_down_v1_a800.json
```

gate/up 正式结果使用
`docs/kernel_notes/results/moe_grouped_w4a16_v3_a800.json`。
`bandwidth_gb_per_s` 保持 `null`；没有 NCU counters 时不从 packed tensor
shape 推断实际 DRAM 流量。除原 token throughput 外，结果同时记录 assignment
throughput、active experts、expert token range 和相对 FP32 oracle 的误差。

## MoE Expert Compute

`bench_moe_expert_compute.py` 将 gate、up、SwiGLU 和 down 串成完整的
Qwen3-30B-A3B expert MLP，并分别计时：

- `per_expert_full`：逐 active expert 执行三次 dense W4A16。
- `gate_up`：两次 grouped W4A16 projection。
- `swiglu`：FP32 gate/up 到 FP16 intermediate 的 vectorized CUDA kernel。
- `down`：grouped W4A16 down projection。
- `full`：上述 grouped 路径的完整 7 次 CUDA launch。

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_expert_compute.py \
  --phase per_expert_full gate_up swiglu down full \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_expert_compute_v1_a800.json
```

完整 8-case grid 在计时前逐阶段进行 correctness comparison。结果记录原
token/assignment throughput、三次 projection 的 TFLOPS、expert token range
和误差；SwiGLU 的 TFLOPS 与所有阶段的 bandwidth 保持 `null`。

## MoE Router

`bench_moe_router.py` 固定真实 Router shape：`H=2048,E=128,top_k=8`，
执行 FP16 linear、FP32 softmax、top-k 与 selected-weight normalization。
默认 case 为 `T=1,4,16,128,512,2048,4096`，覆盖 decode 与
prefill/larger-batch；synthetic Router weight 使用与真实 checkpoint
layer-0 标准差接近的 `std=0.0625`。

四个独立 phase 为：

- `pytorch`：PyTorch full reference。
- `cutlass_gemm`：SM80 FP16 Tensor Core GEMM。
- `cutlass_topk`：V1 两级 warp top-k(8) 和 FP32 selected-weight normalization。
- `cutlass_full`：GEMM 与 routing reduction 的完整路径。

无卡时可以验证 manifest：

```bash
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_router.py --list-cases
```

正式计时使用 CUDA Event；无 CUDA 时明确失败，不输出伪造结果。结构化结果额外
记录 routing-stage 和端到端 top-k set/order match rate；`tflops` 只对包含
Router GEMM 的阶段计算，`bandwidth_gb_per_s` 保持 `null`。

运行完整 A800 baseline：

```bash
CUTLASS_HOME=/root/CUTLASS \
TORCH_CUDA_ARCH_LIST=8.0 \
OMP_NUM_THREADS=1 \
/root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_router.py \
  --phase pytorch cutlass_gemm cutlass_topk cutlass_full \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_router_cutlass_v1_a800.json
```

## MoE Indexed Dispatch → grouped W4A16

`bench_moe_indexed_dispatch.py` 对比物化与索引式两条路径，分别计时 dispatch、
gate projection 和完整 dispatch + gate projection。每个 case 要求 route metadata
以及 grouped W4A16 输出逐元素完全一致。

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_moe_indexed_dispatch.py \
  --warmup-iters 20 \
  --bench-iters 100 \
  --json-out docs/kernel_notes/results/moe_indexed_dispatch_v0_a800.json
```

`logical_dispatch_hidden_copy_bytes` 只描述算法上移除的 hidden read+write，不冒充
实测 DRAM 流量；`bandwidth_gb_per_s` 仍为 `null`。
