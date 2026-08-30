# CUTLASS-based Qwen3-30B-A3B handoff

更新日期：2026-08-30
目标 checkpoint：`/opt/models/Qwen3-30B-A3B-GPTQ-Int4`

## 0. 范围边界

本文只交接 Qwen3-30B-A3B-GPTQ-Int4 的 CUTLASS/CuTe kernel、模型集成、
正确性与性能验证主线。

`unified scheduler`、execution dispatcher、CUDA Graph 调度策略及相关 A/B 属于
另一个会话，不是本文任务。接手者不要根据本文修改、整理或提交那条主线的文件。
开始工作前必须先执行 `git status --short`，保留所有已有修改；当前工作区确实存在
另一个会话尚未提交的改动，因此不要做 reset、checkout、批量 add 或清理。

## 1. 最终目标

最终目标不是“每一个算子都强制使用 CUTLASS”，而是：

1. 在 mini-vLLM 中使用真实 Qwen3-30B-A3B-GPTQ-Int4 checkpoint，稳定完成
   TP=1 的 48 层 prefill、paged decode 和短文本生成。
2. Decoder hot path 使用本项目实现并验证的 CUTLASS/CuTe kernels；允许
   FlashAttention 或 Triton 在实测更优的形状上作为组合后端。
3. 建立可复现的正确性门槛、kernel microbenchmark、端到端 TTFT/TPOT/吞吐
   结果，并解释优化来自哪个算子和哪个阶段。
4. 在同一张 GPU、相同 checkpoint、prompt、输出长度和采样设置下，与官方
   vLLM GPTQ/Marlin 路径做公平对照。
5. 形成一份最终报告：推荐 backend 组合、适用范围、精度边界、性能数据和仍未
   解决的瓶颈均有证据，不用“全 CUTLASS”替代性能结论。

以下不属于最终目标：生产级通用 vLLM、任意 Qwen/MoE checkpoint、TP>1、
AWQ/FP8、多模型 serving 或为了完整性而重写非瓶颈算子。

## 2. 当前结论：功能已经跑通

基于 CUTLASS 的 Qwen3-MoE 已经能够加载完整 checkpoint、常驻约 16 GB 权重、
运行 48 个 Decoder Layer，并通过 mini-vLLM 的 KV cache 和生成路径输出文本。
更准确的称呼是 **CUTLASS-based hybrid backend**，而不是纯 CUTLASS 模型。

核心提交索引：

- `6258f61 feat: integrate CUTLASS Qwen3-MoE with mini-vLLM`
- `a3e8be1 feat: add shape-aware W4A16 auto backend`

### 2.1 当前算子边界

| 模型阶段 | 当前实现 | 状态与建议 |
| --- | --- | --- |
| Token embedding | PyTorch `F.embedding` | 已跑通，不是当前优化重点 |
| Input/final RMSNorm | CUTLASS/CuTe | 已接入并有 reference、测试和 A800 benchmark |
| Q/K/V/O GPTQ W4A16 | CUTLASS 或 Triton | `auto` 已实现，按运行时 `(M,K,N)` 选择 |
| Q/K RMSNorm + RoPE | CUTLASS/CuTe fused | 已接入并验证 |
| Prefill attention core | FlashAttention | 尚无自研 prefill attention；当前推荐保留 Flash |
| Decode attention core | FlashAttention 或 CUTLASS paged decode | 两条路径均能运行；现有证据不足以把 CUTLASS 设为推荐默认 |
| Paged KV-cache write | Triton 或 CUTLASS/CuTe | CUTLASS 路径已接入并验证 |
| Residual add + RMSNorm | CUTLASS/CuTe fused | 已接入并验证 |
| MoE router/top-k | CUTLASS/CuTe | 固定 Qwen3 shape，已接入 |
| MoE dispatch | CUTLASS/CuTe | 已接入，支持 route metadata 和 expert buffer |
| MoE gate/up/SwiGLU/down | grouped W4A16 CUTLASS/CuTe | 已接入完整 128-expert 路径 |
| MoE weighted combine | CUTLASS/CuTe | 已接入 |
| MoE output + residual | PyTorch FP32 add 后转 FP16 | 可作为未来 fusion 候选，必须先证明是瓶颈 |
| LM head | PyTorch `F.linear` | 已跑通；是否优化由端到端占比决定 |

模型组合入口：

- `nanovllm/models/qwen3_moe_cutlass.py`
- `nanovllm/models/qwen3_moe_layer.py`
- `nanovllm/models/qwen3_moe_resident.py`
- `nanovllm/utils/qwen3_moe_checkpoint.py`
- `nanovllm/utils/qwen3_moe_loader.py`
- `nanovllm/models/registry.py`

### 2.2 W4A16 auto 策略

当前只对 attention dense projections 做 shape-aware 选择：

```text
(K=2048, N=4096): M >= 32  -> CUTLASS，否则 Triton  # Q
(K=2048, N= 512): M >= 256 -> CUTLASS，否则 Triton  # K/V
(K=4096, N=2048): M >= 64  -> CUTLASS，否则 Triton  # O
未知 shape: Triton
```

因此已测的 `batch=4, prompt=128` workload 中，大 M prefill 使用 CUTLASS，
小 M decode 使用 Triton。MoE grouped experts 始终使用 CUTLASS grouped W4A16，
不由这个表选择。

注意：`Config` 和 `bench.py` 当前默认仍是 `quant_gemm_backend="cutlass"`，
`auto` 必须显式指定；尚未满足切换全局默认的证据要求。

## 3. 已建立的正确性证据

### 3.1 Checkpoint 和单层

- 目标 layer 0 的 1557 个 tensor 全部映射成功：1557 expected / 1557 actual，
  无 missing、unexpected、shape 或 dtype mismatch。
- Layer-0 T=1 与 T=8 的 reference/CUTLASS 分段比较通过；router top-k IDs 和
  expert offsets 一致，block max error 为 `0.001953125`。
- 相关记录：`docs/kernel_notes/qwen3_moe_layer0_integration.md`。

### 3.2 真实投影与 48 层累积

- 21 个真实权重 projection case 均通过既有容差。
- CUTLASS 和 Triton 的小连续误差可能在 MoE top-8/top-9 极小 margin 处改变
  expert set，随后被 48 层和自回归反馈放大。
- 因此 exact generated-token equality 是诊断信号，不是唯一正确性 gate。
- 详细归因：`docs/kernel_notes/qwen3_moe_dense_w4a16_accuracy.md`。

### 3.3 固定语义/NLL gate

`auto` 对 Triton 的五类语义 prompt、48 层 teacher-forced suite 已通过：

| 指标 | 结果 | 门槛 |
| --- | ---: | ---: |
| case | 5/5 | 全部通过 |
| final top-1 | 5/5 | 诊断项 |
| teacher-forced tokens | 275 | 诊断项 |
| minimum local route-set overlap | 0.999743 | >= 0.999 |
| worst local block relative L2 | 0.003695 | <= 0.005 |
| aggregate NLL delta | +0.003409 | <= 0.01 |
| aggregate auto/Triton perplexity | 1.003415x | 诊断项 |
| worst case perplexity ratio | 1.037624x | <= 1.05 |

原始结果：
`docs/kernel_notes/results/qwen3_moe_dense_accuracy_auto_a800.json`。

端到端生成 token 在旧 3-repeat A/B 中与 Triton 精确匹配 9/12 requests，和全
CUTLASS 相同；这与已定位的 near-tie MoE routing 现象一致。后续修改不能简单把
9/12 当成失败，也不能忽略它；必须继续同时报告 exact-token diagnostic 和语义 gate。

## 4. 已建立的性能证据

### 4.1 固定 backend 2x2 归因

在 A800、4 sequences、prompt 128、output 16、eager、每 profile 3 次的结果中：

- 全局 CUTLASS dense W4A16 显著改善 prefill/TTFT，但使 decode TPOT 回退。
- CUTLASS decode attention 相对 Flash 的影响很小且跨重复波动，没有形成可靠优势。
- 因此当前建议保留 Flash attention，并对 dense W4A16 使用 phase/shape-aware policy。

记录：

- `docs/kernel_notes/qwen3_moe_backend_2x2_pilot.md`
- `docs/kernel_notes/results/qwen3_moe_backend_2x2_pilot_a800.json`

### 4.2 auto 端到端 A/B

同一已测 workload 的 profile 中位数：

| Dense W4A16 | TTFT | TPOT | Decode step p50 | Output token/s |
| --- | ---: | ---: | ---: | ---: |
| Triton | 591.200 ms | 182.722 ms | 181.059 ms | 19.206 |
| CUTLASS | 389.033 ms | 217.174 ms | 216.648 ms | 17.550 |
| auto | 392.015 ms | 180.258 ms | 179.264 ms | 20.672 |

相对 Triton，auto 的中位数结果为：

- TTFT `1.508x`
- output throughput `1.076x`
- TPOT `1.014x`（逐轮 `0.979–1.033x`，应解释为基本持平）
- decode step `1.010x`

记录：

- `docs/kernel_notes/w4a16_auto_backend.md`
- `docs/kernel_notes/results/w4a16_auto_threshold_a800.json`
- `docs/kernel_notes/results/qwen3_moe_w4a16_auto_ab_a800.json`

这些数字只支持当前 A800 和当前 workload，不支持跨 batch/context 的通用性能声明。

## 5. 当前硬约束和环境

| 项目 | 当前值 |
| --- | --- |
| 项目 Python | `/root/miniconda3/bin/python` |
| Python / PyTorch / CUDA / Triton | 3.12.3 / 2.5.1+cu124 / 12.4 / 3.1.0 |
| GPU | NVIDIA A800 80GB PCIe，driver 590.48.01 |
| CUTLASS headers | `/root/CUTLASS/include` |
| Checkpoint | `/opt/models/Qwen3-30B-A3B-GPTQ-Int4/model.safetensors` |
| Upstream vLLM Python | `/root/autodl-tmp/venvs/qwen-vllm/bin/python` |
| Upstream vLLM | 0.8.4，PyTorch 2.6.0+cu124 |

所有仓库 Python 命令先读 `.agents/platform.md`，使用其中的解释器。不要使用
`python`、`python3`、`/usr/bin/python3`，也不要照抄旧 benchmark README 中的
过期解释器。AutoDL 环境需要显式设置：

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 <python> ...
```

目标 kernel contract 当前固定为：FP16、GPTQ INT4、group size 128、
`desc_act=false`、H=2048、Hq=32、Hkv=4、D=128、128 experts、top-k=8、
expert intermediate=768、TP=1。未知 layout 必须明确拒绝或回退，不能静默套用。

Nsight Compute 2024.1.1 当前不可用硬件计数器：
`RmProfilingAdminOnly: 1`，容器无所需管理权限，会得到
`ERR_NVGPUCTRPERM`。在平台权限恢复前，不得声称取得 occupancy、DRAM、L2 或
warp-stall 计数器；可以使用 CUDA Events、同步 step timing 和必要时的 PyTorch
Profiler 做方向判断，但要明确证据等级。

## 6. 必须完成的遗留工作

### P0.1 扩展 auto 的形状泛化验证

当前 auto 只在一个端到端 workload 上完成正式 3-repeat A/B。下一步先建立独立、
结构化、轮换执行顺序的 sweep，不要立即改默认值。

建议最小矩阵：

```text
batch:       1, 4, 16
prompt:      128, 512
output:      16
profiles:    flash+triton, flash+cutlass, flash+auto
repeats:     >= 3，profile 顺序轮换
扩展 case:   batch 1/4, prompt 2048, output 64
```

每个 run 保存原始 JSON，至少聚合 TTFT p50/p90、TPOT p50/p90、decode-step、
prefill/decode wall time、output/total tokens/s、峰值显存和 exact token diagnostic。

建议验收：

- auto TTFT 相对同 case 最优 prefill backend 回退不超过 5%。
- auto TPOT 相对 Triton 回退不超过 5%。
- 不出现某类 shape 持续超过 5% 的 output-throughput 回退。
- 若失败，先按真实 `(M,K,N)` 数据重新标定阈值，不按 prefill/decode 名称硬编码。
- 阈值变化后重新运行第 3.3 节语义 gate。

完成该矩阵后，才决定是否把 Qwen3-MoE 的默认 dense backend 从 `cutlass` 改为
`auto`。不要把 `auto` 直接设为仓库所有模型的通用默认。

### P0.2 建立与官方 vLLM 的公平性能 baseline

现有 `scripts/qwen3_gptq_smoke.py` 只证明 vLLM 0.8.4 能加载本地 checkpoint 和
生成文本，不是公平 benchmark。需要新增或整理一个隔离进程 A/B harness：

- mini-vLLM 使用最终候选组合（预计 Flash + CUTLASS 周边 + W4A16 auto）。
- upstream vLLM 明确记录 `auto/gptq_marlin` 实际 backend。
- 两侧使用相同文本 prompt、tokenizer/chat template、最大上下文、输出长度、seed、
  近 greedy 采样和 EOS policy。
- 分开记录冷启动/权重加载和 warm 后 TTFT、TPOT、output tokens/s、峰值显存。
- 每 profile 至少 3 次，轮换顺序；不要比较一个冷 run 和一个热 run。
- 保存原始输出 token IDs 和结构化 JSON，同时解释框架功能差异。

最终报告必须回答：mini-vLLM 当前和 upstream vLLM 的差距主要来自 attention、
MoE expert、LM head、kernel launch，还是框架调度/执行开销。没有归因时不要继续
盲目增加 kernel。

### P0.3 冻结最终推荐组合与模型 smoke

泛化矩阵和 upstream 对照完成后：

1. 明确推荐组合以及为什么不是全 CUTLASS。
2. 让模型 smoke 可以显式选择并记录 `decode_attention_backend`、
   `kv_cache_write_backend` 和 `quant_gemm_backend=auto`；当前
   `run_qwen3_moe_minivllm_smoke.py` 硬编码全 CUTLASS 周边且没有显式传 auto。
3. 用至少四个固定、有语义和格式约束的 prompt 完成短文本生成，保存 token IDs、
   backend echo、环境和 commit。
4. 重跑 semantic/NLL gate、相关单测和端到端 benchmark。

修改 smoke 或通用 benchmark 前，先确认另一个会话已结束并清理/提交它拥有的
工作区修改，避免覆盖统一调度器工作。

### P0.4 写最终模型级结论

新增一份最终 report，至少包含：

- 模型/量化 layout 和支持边界。
- 每个 Decoder stage 的实际 backend。
- correctness 层级：单 kernel、单 layer、48 层、semantic/NLL、端到端。
- microbenchmark 与端到端结果，baseline、硬件、软件、命令、重复次数。
- 与 upstream vLLM 的公平对照。
- 已知 near-tie MoE routing 数值行为。
- 当前瓶颈和下一算子的证据化选择。

## 7. 只有 profiling 证明后才做的优化

以下是候选，不是默认待办：

1. 自研 prefill attention：当前 prefill 始终使用 FlashAttention。只有端到端归因
   显示它是主要差距时才开始 CUTLASS/CuTe prefill kernel。
2. CUTLASS paged decode attention 继续优化：当前相对 Flash 没有稳定优势；先扩展
   batch/context 矩阵再决定。
3. MoE combine + residual fusion，或 combine + 下一层 RMSNorm fusion。
4. LM head GEMM、embedding 或 sampler 优化。
5. 更细的 grouped-expert 小 `M_e` 策略或专家路由 skew specialization。

不要为了“CUTLASS 覆盖率”实现这些项目；只根据同一公平 baseline 下的阶段耗时和
可复现实验选择一个。

## 8. 推荐接手顺序

1. **保护工作区**：确认另一个会话的未提交文件，绝不覆盖或顺手提交。
2. **读基线文档**：先读本 handoff、`w4a16_auto_backend.md`、
   `qwen3_moe_dense_w4a16_accuracy.md` 和 `qwen3_moe_backend_2x2_pilot.md`。
3. **复核环境与 smoke**：确认 model、CUTLASS headers、FlashAttention 和两套
   Python 环境可用。
4. **实现 auto sweep harness**：先写 CLI/schema/unit test，再上 A800 跑结果。
5. **根据 sweep 决定阈值/default**，任何修改后重跑语义 gate。
6. **实现 upstream vLLM 公平 A/B**。
7. **写最终报告并选择下一个 kernel**。

## 9. 可直接使用的命令

### Checkpoint manifest

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B \
  scripts/inspect_qwen3_moe_checkpoint.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --layer-index 0 \
  --json-out /tmp/qwen3_moe_layer0_manifest.json
```

### mini-vLLM 全 CUTLASS功能 smoke

此入口当前用于证明功能，不代表最终推荐性能组合：

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B \
  scripts/run_qwen3_moe_minivllm_smoke.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --max-new-tokens 24 \
  --max-model-len 256 \
  --gpu-memory-utilization 0.5 \
  --summary-json /tmp/qwen3_moe_minivllm_smoke.json
```

### auto 语义/NLL gate

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B \
  scripts/evaluate_qwen3_moe_dense_accuracy.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --manifest benchmarks/quality_prompts/qwen3_moe_dense_accuracy.json \
  --candidate-backend auto \
  --seed 20260923 \
  --json-out /tmp/qwen3_moe_dense_accuracy_auto.json
```

### 单个 mini-vLLM auto 性能 case

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B bench.py \
  --model /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --num-seqs 4 --input-len 128 --output-len 16 \
  --max-model-len 512 --max-num-batched-tokens 512 \
  --engine-max-num-seqs 4 --gpu-memory-utilization 0.5 \
  --temperature 0.00001 --seed 20260920 --enforce-eager \
  --decode-attention-backend flash \
  --kv-cache-write-backend cutlass \
  --rms-norm-backend cutlass \
  --qk-norm-rope-backend cutlass \
  --quant-gemm-backend auto \
  --json-out /tmp/qwen3_moe_flash_auto.json
```

### 官方 vLLM 功能 smoke

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/autodl-tmp/venvs/qwen-vllm/bin/python -B \
  scripts/qwen3_gptq_smoke.py \
  --model /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --max-new-tokens 32 \
  --max-model-len 512 \
  --gpu-memory-utilization 0.5 \
  --quantization gptq_marlin \
  --enforce-eager
```

### Model/kernel 相关单测

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -m unittest \
  tests.test_model_registry \
  tests.test_qwen3_moe_checkpoint \
  tests.test_qwen3_moe_loader \
  tests.test_qwen3_moe_model \
  tests.test_qwen3_moe_resident \
  tests.test_qwen3_moe_model_backend_compare \
  tests.test_qwen3_moe_dense_accumulation \
  tests.test_qwen3_moe_dense_accuracy_suite
```

运行真实 GPU benchmark 前先执行窄单测；性能结果必须包含 warmup、CUDA 同步、
原始 JSON、GPU/软件版本和 Git commit/dirty 状态。

## 10. 交付完成定义

只有同时满足以下条件，才可以把这条主线标记为完成：

- 目标 checkpoint 的 mini-vLLM TP=1 端到端生成稳定通过。
- 最终推荐 backend 在扩展 shape 矩阵上没有未解释的明显 TTFT/TPOT 回退。
- semantic/NLL gate 通过；near-tie token divergence 有记录且不被隐藏。
- upstream vLLM 公平 A/B 已归档，差距有阶段级解释。
- 每个性能数字能追溯到命令、原始 JSON、硬件、软件和 commit。
- 最终报告明确哪些部分使用 CUTLASS、FlashAttention、Triton 或 PyTorch。
- 工作区中另一个会话的 unified scheduler 内容没有被本主线误改或误提交。
