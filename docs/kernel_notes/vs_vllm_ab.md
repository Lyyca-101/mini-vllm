# mini-vLLM vs upstream vLLM (gptq_marlin) 公平 A/B（P0.2）

更新日期：2026-08-30
任务来源：`docs/qwen3_moe_cutlass_handoff.md` P0.2
Checkpoint：`/opt/models/Qwen3-30B-A3B-GPTQ-Int4`（TP=1）

## 1. 目的

在相同 GPU、相同 checkpoint、相同 token-ID 输入、近 greedy 采样与相同
输出长度下，建立 mini-vLLM 与官方 vLLM 0.8.4 `gptq_marlin` 的公平性能
基线，并回答 handoff 的归因问题：差距主要来自 attention、MoE expert、
LM head、kernel launch，还是框架调度/执行开销。

## 2. 方法

- Harness：`bench_vs_vllm.py`（driver）+ `scripts/run_ab_side.py`
  （双侧 runner）；单测 `tests/test_bench_vs_vllm.py`（23 tests）。
- 每侧每 case 独立进程：记录冷启动（引擎构造耗时 + 显存增量）→
  warmup → 测量；双侧顺序按 `(repeat + case)` 奇偶轮换，3 repeats。
- 输入一致性：driver 用模型自带 tokenizer 编码固定文本（`bench.py`
  TEXT_PROMPTS 循环取用），以**显式 token IDs** 传给双侧
  （vLLM 侧 `TokensPrompt`），排除环境间 tokenizer 差异。
- 采样对称：双侧 temperature=0.01（vLLM 会把 <0.01 钳上去，取两侧
  共同合法值）、`ignore_eos`、固定 `max_tokens=64`、相同 seed；相同
  `max_model_len`/`max_num_seqs`/`max_num_batched_tokens`。
- 计时口径：mini 侧在引擎 step 边界打时间戳；vLLM 0.8.4 V1 离线 API
  不外露 per-request metrics，改用 `AsyncLLM` streaming 的客户端
  chunk 时间戳（含 IPC/detokenize，对 vLLM 略不利，差距只会更大）。
- mini 侧配置 = 最终候选组合：flash decode attention + CUTLASS 周边 +
  W4A16 auto（P0.1 后的默认）+ CUDA Graph 开启（smoke 已验证
  graph replay 覆盖全部 decode token）。

> **归档说明（2026-09-01）**：`results/vs_vllm_ab_raw/` 的逐 run 原始
> 记录（含 workload token 转储）已停止 git 追踪——聚合汇总
> `vs_vllm_ab.json` / `vs_vllm_ab_large.json` 覆盖 note 引用的全部
> 信息量；原始目录归档在持久网盘 `/root/autodl-fs/results-archive/
> vs_vllm_ab_raw/`。`.gitignore` 含对应规则，后续运行的新 raw 不再
> 进库。

## 3. 环境

```text
GPU            NVIDIA A800 80GB PCIe, driver 590.48.01
mini-vLLM      /root/miniconda3/bin/python, torch 2.5.1+cu124, Triton 3.1.0
upstream vLLM  /root/autodl-tmp/venvs/qwen-vllm/bin/python, vLLM 0.8.4,
               torch 2.6.0+cu124
量化            mini: 本仓库 CUTLASS/Triton W4A16 + auto
               vLLM: gptq_marlin（VllmConfig echo 确认生效）
gpu_mem_util   0.5 双侧；seed 20260920；temperature 0.01
```

矩阵：`1:128:64 / 4:128:64 / 16:512:64 / 4:2048:64`（batch:prompt:output）。
原始 payload 24 份 + 汇总：
`results/vs_vllm_ab_raw/`、`results/vs_vllm_ab.json`。

## 4. 结果（3-repeat 中位数）

| case | 侧 | load_s | TTFT p50 | TPOT p50 | out tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| b1_p128 | mini / vllm | 27.4 / 71.2 | 0.273 / 0.064 | 0.0762 / 0.0099 | 12.6 / 93.1 |
| b4_p128 | mini / vllm | 27.9 / 71.1 | 0.396 / 0.157 | 0.0814 / 0.0156 | 46.4 / 227.8 |
| b16_p512 | mini / vllm | 30.9 / 71.9 | 2.782 / 0.303 | 0.0810 / 0.0243 | 129.9 / 554.8 |
| b4_p2048 | mini / vllm | 29.7 / 71.5 | 2.817 / 0.828 | 0.0799 / 0.0156 | 32.6 / 141.5 |

mini/vllm 比值：TTFT 4.30 / 2.52 / 9.18 / 3.40；TPOT 7.69 / 5.22 /
3.34 / 5.13；吞吐 0.136 / 0.204 / 0.234 / 0.231；冷启动 mini 快
2.3–2.6x。跨框架 token 一致性 72/75（b4_p128 9/12，其余全同）。

## 5. 归因

> **勘误（2026-08-30，相位剖分后）**：本节第一版曾把 decode 差距归因于
> 每步宿主（Python）开销。`scripts/profile_step_phases.py` 的相位剖分
> 证明该结论错误：宿主相位合计 <1.5ms，GPU forward 本身就是
> ~76ms。以下为修正后的归因；上一条 commit message 中的旧表述以本节
> 为准。

相位剖分（`results/step_phase_profile_b{1,4,16}_a800.json`，方法为
方法级 perf_counter 包装 + CUDA events，不改动 engine 代码）：

```text
bs=1/4/16 的 single step p50：
  schedule        0.038 / 0.058 / 0.143 ms
  prepare_inputs  0.165 / 0.173 / 0.207 ms
  run_model_cpu   0.333 / 0.327 / 0.384 ms
  sampler         0.306 / 0.324 / 0.422 ms
  commit          0.012 / 0.019 / 0.043 ms
  forward_gpu    75.512 / 75.721 / 76.863 ms   ← step 的全部
  step_wall       76.372 / 76.646 / 78.100 ms
  residual（.tolist() 同步等待 GPU 尾部）≈ forward_gpu
extend step（bs=4, M=512, eager）：run_model_cpu ≈ forward_gpu ≈ 370ms
```

1. **decode 差距（3.3–7.7x）是 GPU kernel 执行时间，不是宿主开销。**
   宿主各相位合计 <1.5ms；CUDA Graph 内 48 层 forward 实测 ~76ms 且
   随 batch 几乎不变（权重流送特征：小 batch 下每 step 必读字节数对
   batch 不敏感）。对照 roofline：每 step 激活字节 ~1.4–4.1GB，本卡
   实测纯读流送带宽 ~1.52TB/s（16GB sum-reduce，3 次预热 + 10 次取
   最优；copy 读写混合 ~1.60TB/s），下限 ~0.9–2.7ms；即当前 kernel 的
   有用字节吞吐 18–54GB/s，仅达可达带宽的 **1.2–3.5%**，高出下限
   28–83 倍；vLLM 引擎侧（扣除客户端 IPC 后 ~10–20ms）约高出下限
   4–11 倍。两侧差距的本质是 kernel 效率差距（约 5–8 倍）。
2. **prefill 差距（2.5–9.2x）来自 eager extend + 同样的 kernel 效率。**
   M=512 的 eager forward ~370ms（0.72ms/token），CPU 提交与 GPU 执行
   等长（eager launch-bound）；vLLM 同 workload TTFT 157ms。mini 的
   prefill 吞吐 ~2.9K tok/s vs vLLM 9.9–27K tok/s。
3. **冷启动 mini 快 2.3–2.6x**（无 marlin repack、初始化简单）。
4. **数值行为**：72/75 请求的输出 token 与 vLLM 完全一致，分叉与
   已知 near-tie 现象同源，不构成正确性问题。

## 6. 对下一步的指导

decode 是 kernel-bound：优先级回到**算子效率**本身，与 CUTLASS 主线
一致（无需转向 engine/宿主工程）：

1. **定位 76ms 的 per-kernel 分布**（PyTorch Profiler 表级即可，宿主
   已排除），重点嫌疑：grouped W4A16 在 M_e≈1 的效率（handoff 第 7 节
   已列为候选）、dense W4A16 小 M 的 Triton 路径、逐层 norm/RoPE 小
   kernel 的固定开销。
2. **小 M_e grouped GEMM 专项**：按 (M_e, K, N) 建 microbenchmark
   对照 marlin 量级的带宽利用率，先测后改。
3. prefill 侧同理（eager 的 launch 开销是次要因素，kernel 效率是主因）。
4. 宿主路径当前不是瓶颈（<1.5ms/step），无需投入。

## 7. 证据边界

- 单卡 A800、单 checkpoint、TP=1、近 greedy、固定输出 64；不支持外推
  到其它 GPU/更长输出/TP>1/在线到达模式。
- vLLM TPOT 为客户端 chunk 时间戳（含 V1 引擎 IPC 与 detokenize），
  mini 为引擎 step 边界；口径差异使 mini 略占优，实际引擎级差距更大。
- vLLM 计数为 V1 引擎（0.8.4 默认）；未对照 V0。
- 温度 0.01 双侧相同但非严格 greedy；分叉请求已归档原始 token IDs。

## 9. 2026-09-01 重跑：decode 侧达到持平至略优（kernel 线收口后的对照）

日期：2026-09-01；环境同 §3，但 vLLM 侧环境重建于网盘
`/root/autodl-fs/venvs/qwen-vllm`（vllm 0.8.4 + torch 2.6.0+cu124，
**transformers 必须 pin 4.51.3**——默认解析到 5.x 会在 tokenizer
初始化崩掉 `all_special_tokens_extended`；兼容 wheel 已存入
`/root/autodl-fs/wheels`，安装命令加 `transformers==4.51.3` 即可）。
mini 侧为当日 `cutlass/qwen3-moe` HEAD（decode 13.13ms/extend
130.2ms 的 V7+splitK+fp16+router 线）。

### 9.1 结果（3-repeat 中位数，`results/vs_vllm_ab.json`）

| case | 侧 | load_s | TTFT p50 | TPOT p50 | out tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| b1_p128 | mini / vllm | 22.1 / 88.7 | 0.112 / 0.063 | 0.0135 / 0.0099 | 66.5 / 93.3 |
| b4_p128 | mini / vllm | 22.5 / 88.0 | 0.136 / 0.157 | 0.0146 / 0.0153 | 242.0 / 228.2 |
| b16_p512 | mini / vllm | 23.4 / 88.4 | 0.644 / 0.303 | 0.0164 / 0.0242 | 609.9 / 560.1 |
| b4_p2048 | mini / vllm | 23.1 / 87.9 | 0.676 / 0.829 | 0.0151 / 0.0156 | 157.2 / 141.3 |

mini/vllm 比值：TTFT 1.77 / 0.87 / 2.13 / 0.82；TPOT **1.37 / 0.96 /
0.68 / 0.97**；吞吐 **0.71 / 1.06 / 1.09 / 1.11**；冷启动 mini 快
**3.9x**。token 一致性 71/75（b1 8/12 平局分叉，b16 48/48、
b4_p2048 12/12、b4_p128 3/3）。

### 9.2 与 §4 归档（v6 时代）的对比

| 指标 | v6 归档（76ms decode 线） | 本次（13.1ms decode 线） |
| --- | --- | --- |
| TPOT 比值 | 3.34–7.69x 慢 | 0.68–1.37x（b4/b16 占优，b1 仍慢） |
| 吞吐比值 | 0.14–0.23x | **0.71–1.11x** |
| TTFT 比值 | 2.52–9.18x 慢 | 0.82–2.13x |
| 冷启动 | 2.3–2.6x 快 | 3.9x 快 |

- b4/b4_p2048 的 TPOT 与 vLLM 持平（比值 0.96–0.97，噪声内），b16
  TPOT 快 32%、吞吐 +9%；即 §5 归因的"kernel 效率差距 ~5–8x"已由
  V7 线的 CUTLASS/Triton kernel 路径收回。
- 仍输的两处与已知边界吻合：b1（固定 step 成本占比高，decode 优化
  面向 b4+）与 b16 TTFT（8192-token chunked prefill，extend 线
  130ms/0.36ms·tok⁻¹ 尚未图化——正是 extend note §4.3 的 1.41x
  上限所在）。

### 9.3 大 batch / 长上下文扩展（2026-09-01 追加）

同环境同方法（`results/vs_vllm_ab_large.json`，3-repeat 中位数）：

| case | TTFT (mini/vllm) | TPOT 比值 | 吞吐比值 | tokens |
| --- | ---: | ---: | ---: | ---: |
| b32_p2048 | 4.99 / 0.90 s | **0.59** | 0.51 | 96/96 |
| b64_p2048 | 5.81 / 0.97 s | **0.38** | 0.34 | 192/192 |
| b16_p4096 | 5.34 / 1.68 s | **0.76** | 0.51 | 48/48 |
| b8_p8192 | 5.94 / 3.51 s | **0.94** | 0.67 | 24/24 |

- **TPOT 在 32–64 并发下快 1.7–2.6x**：batch 摊薄每 token 成本后，
  decode 侧的 kernel 效率优势显性化。
- TTFT 差距随 prefill 总 token 数放大（65–131K token 的 chunked
  prefill 仍为 eager 路径；extend note §4.3 已测图捕获 1.41x 上限，
  是该差距的主修复项）。吞吐比值同时含 prefill 期，故低于 TPOT 比值。
- 大 batch/长上下文 case 的 token 一致性全对（360/360）。

## 10. 复现命令

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B bench_vs_vllm.py \
  --json-out docs/kernel_notes/results/vs_vllm_ab.json

# 单测（CPU）
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -m unittest tests.test_bench_vs_vllm
```
