# Qwen3-30B-A3B-GPTQ-Int4 CUTLASS 路线最终报告（P0.4）

日期：2026-08-30
分支：`cutlass/qwen3-moe`（自 `5d12ce8` 切出）
任务来源与完成定义：`docs/qwen3_moe_cutlass_handoff.md`
结论状态：**P0.1–P0.4 全部完成，本主线收口。**

## 1. 支持边界

- 目标 checkpoint：`/opt/models/Qwen3-30B-A3B-GPTQ-Int4`，TP=1，FP16 激活，
  GPTQ INT4、group size 128、`desc_act=false`。
- kernel contract 固定：H=2048、Hq=32、Hkv=4、D=128、E=128、top-k=8、
  expert intermediate=768。未知 layout 显式拒绝（`_validate_target_spec`）。
- TP>1、AWQ/FP8、其它 MoE checkpoint 均为显式不支持。

## 2. 最终推荐 backend 组合（P0.3 冻结）

| 阶段 | backend | 依据 |
| --- | --- | --- |
| decode attention | **flash** | 2x2 pilot：CUTLASS paged decode 无稳定优势 |
| KV cache 写入 | **cutlass** | 已验证，无争议 |
| RMSNorm / QK-norm+RoPE | **cutlass** | 已验证，无争议 |
| dense W4A16（Q/K/V/O） | **auto**（按 `(M,K,N)` 阈值路由） | P0.1 sweep：8/8 case gate 通过 |
| MoE grouped W4A16 | **cutlass**（唯一路径） | 全程 |

默认值机制：`Config.quant_gemm_backend=None`（未指定）由 registry 按模型族
解析为 qwen3_moe→`auto`、其余→`cutlass`；显式传参优先（commit `8b99d99`）。
推荐组合已通过：

- `run_qwen3_moe_cudagraph_smoke.py --quant-gemm-backend auto`：12/12
  case，pure-decode replay 与 heterogeneous split 的 logits/Top-1/KV
  误差全 0（`docs/qwen3_moe_cudagraph_auto_a800_20260830.json`）。
- `run_qwen3_moe_minivllm_smoke.py`（现为推荐组合默认，显式 echo）：
  4 个语义 prompt 通过，logits 对比通过
  （`docs/qwen3_moe_minivllm_smoke_recommended_a800_20260830.json`）。

## 3. 正确性层级（全部通过）

1. 单 kernel / 单层：layer-0 1557 tensor 全映射；T=1/T=8 分段对比通过。
2. 真实投影：21 个 case 通过既有容差
   （`qwen3_moe_dense_w4a16_accuracy.md`）。
3. 语义/NLL gate：五类语义 prompt、48 层 teacher-forced；
   route overlap ≥0.999、NLL delta ≤0.01、worst PPL ratio ≤1.05
   （原始：`qwen3_moe_dense_accuracy_auto_a800.json`；
   默认切换后复跑：`qwen3_moe_dense_accuracy_auto_rerun_a800_20260830.json`）。
4. 端到端：cudagraph smoke、minivllm smoke（上文）；
   与 upstream vLLM 的 token 一致性 72/75（near-tie 分叉已归档）。

known behavior：CUTLASS/Triton 的微小数值差在 MoE top-8/top-9 近平局处
可能改变 expert set，经 48 层放大导致个别请求 token 分叉（9/12、3/12 等），
属诊断信号非错误；语义 gate 与 exact-token 诊断始终分开报告。

## 4. 性能结论（A800 80GB）

### 4.1 backend 内部对比（P0.1，`w4a16_auto_sweep.md`）

- auto vs Triton：TTFT 1.17–2.25x、TPOT ±2.5% 内、吞吐 1.04–1.64x，
  无任何 shape 类回退；`AUTO_CUTLASS_MIN_M` 阈值经实证无需修改。
- b1_p128 上 auto（混合路由）快于两个纯 backend，证明阈值方向正确。

### 4.2 对 upstream vLLM 0.8.4 gptq_marlin（P0.2，`vs_vllm_ab.md`）

- TPOT 3.3–7.7x 慢、TTFT 2.5–9.2x 慢、吞吐 0.14–0.23x、冷启动快
  2.3–2.6x、token 72/75 一致。

### 4.3 差距归因（相位剖分，`step_phase_profile_b{1,4,16}_a800.json`）

> 本节修正了 P0.2 提交时"宿主开销主导"的错误推断。

- decode step 是 **kernel-bound**：宿主相位合计 <1.5ms（schedule 0.04–
  0.14、prepare 0.17–0.21、sampler 0.31–0.42、commit 0.01–0.04ms），
  CUDA Graph 内 48 层 forward 实测 75.5/75.7/76.9ms（bs=1/4/16），随
  batch 几乎不变（权重流送特征）。
- 对照 roofline：每 step 激活字节 ~1.4–4.1GB，本卡实测纯读流送带宽
  ~1.52TB/s（16GB sum-reduce 实测；copy 读写混合 ~1.60TB/s），下限
  ~0.9–2.7ms → 当前 kernel 有用字节吞吐 18–54GB/s，仅达可达带宽的
  **1.2–3.5%**；vLLM 引擎侧约 4–11 倍于下限。
  **两侧 decode 差距的本质是 kernel 效率差距（~5–8 倍）。**
- prefill：M=512 eager forward ~370ms（0.72ms/token，eager launch-bound
  叠加同源 kernel 效率）；vLLM 同 workload TTFT 157ms。

## 5. 下一算子的证据化选择（按 handoff 第 7 节流程）

由 4.3 的归因直接推出，优先级为：

1. **小 `M_e` grouped W4A16（MoE expert GEMM）带宽利用率专项**：建立
   `(M_e, K, N)` microbenchmark，以 marlin 量级的带宽百分比为标尺；
   这是 76ms/step 中最大嫌疑（handoff 已列候选，本报告给出定量依据）。
2. **dense W4A16 小 M 路径**（当前 auto 在 decode 路由到 Triton）同法
   对照。
3. 逐层 norm/RoPE 小 kernel 的固定开销归并测量。
4. 明确**不做**：宿主路径工程（实测 <1.5ms/step，非瓶颈）、CUTLASS
   prefill attention（prefill 差距主因已归到 GEMM kernel 与 eager，
   FlashAttention 保留）、LM head/embedding（无端到端占比证据）。

## 6. 交付物索引

```text
kernel/代码        kernels/（attention/moe/norm/quant_gemm）+ nanovllm/models/*
工具              bench_w4a16_auto_sweep.py, bench_vs_vllm.py,
                  scripts/run_ab_side.py, scripts/profile_step_phases.py,
                  scripts/run_qwen3_moe_{cudagraph,minivllm}_smoke.py
单测              tests/test_bench_w4a16_auto_sweep.py,
                  tests/test_bench_vs_vllm.py 等（本线新增 53 tests）
记录              docs/kernel_notes/{w4a16_auto_sweep,vs_vllm_ab}.md
结果              docs/kernel_notes/results/（sweep 72 份、A/B 24 份、
                  相位剖分 3 份、gate 复跑、smoke echo）
提交              421192b → 6041ca8 → 8b99d99 → 2928c96 →（本报告提交）
```

## 7. 遗留与边界

- 本报告所有数字仅覆盖 A800、目标 checkpoint、TP=1、eager（4.1/4.2 的
  mini 侧 A/B 带 graph）与固定短输出；不外推其它硬件/长度/TP。
- Nsight 计数器在当前容器不可用（`ERR_NVGPUCTRPERM`），kernel 分类的
  带宽百分比由"字节数 ÷ 实测时间 ÷ 可达带宽"推算，属计算式而非计数器
  式证据；权限恢复后应按 AGENTS.md 补 DRAM/L2/occupancy 计数。
- 76ms 的 per-kernel 分解（哪个算子占大头）尚无表级数据，是第 5 节
  第一项工作的输入，不阻塞本线收口。
