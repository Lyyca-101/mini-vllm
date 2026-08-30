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

## 3. 环境

```text
GPU            NVIDIA A800 80GB PCIe, driver 590.48.01
mini-vLLM      /root/miniconda3/bin/python, torch 2.5.1+cu124, Triton 3.1.0
upstream vLLM  /root/autodl-tmp/venvs/qwen-vllm/bin/python, vLLM 0.8.4,
               torch 2.6.0+cu124
量化            mini: 自研 CUTLASS/Triton W4A16 + auto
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

1. **decode 差距（3.3–7.7x）主导因素是每步宿主开销，不是算子。**
   mini 的 TPOT 在 batch 1→16 几乎恒定（76→81ms），vLLM 则随 batch
   从 9.9 涨到 24.3ms。与 batch 无关的 ~70ms 是 Python 步进循环的串行
   成本（unified layout 构建、graph 静态输入拷贝、采样、KV commit）。
   CUDA Graph 已消除 kernel launch 串（smoke 确认 replay 全覆盖 decode
   token），但消除不了宿主簿记。roofline 访存下限 ~1–3ms/step，
   vLLM 实测 ~10ms，mini ~76ms。
2. **prefill 差距（2.5–9.2x）来自 eager extend 路径 + kernel 效率。**
   extend 无法走 decode graph，回到 launch/dispatch-bound；mini 的
   prefill 吞吐 ~2.9K tok/s（8192 token 恒定 ~2.8s），vLLM 9.9–27K
   tok/s（其中 p2048 因长上下文二次方 attention 更重而偏低，属正常）。
3. **冷启动 mini 快 2.3–2.6x**（无 marlin repack、初始化简单）。
4. **数值行为**：72/75 请求的输出 token 与 vLLM 完全一致，分叉与
   已知 near-tie 现象同源，不构成正确性问题。

## 6. 对下一步的指导

按本归因，"继续增加自研 kernel"不能收敛 decode 差距（即使 kernel 达到
marlin 水平，TPOT 下限仍被 ~70ms 宿主成本钉住）。优先级排序：

1. **每步宿主路径瘦身**：step 循环内的布局/拷贝/簿记异步化或下沉，
   目标把 mini TPOT 拉向 kernel 时间（先以 batch 无关成本 <20ms 为
   里程碑）。
2. **prefill 路径**：extend 的 launch 开销与 W4A16 kernel 效率
   （对照 marlin 的 27K tok/s）。
3. 之后才是算子级优化（MoE/attention），且需在本 baseline 上量化。

## 7. 证据边界

- 单卡 A800、单 checkpoint、TP=1、近 greedy、固定输出 64；不支持外推
  到其它 GPU/更长输出/TP>1/在线到达模式。
- vLLM TPOT 为客户端 chunk 时间戳（含 V1 引擎 IPC 与 detokenize），
  mini 为引擎 step 边界；口径差异使 mini 略占优，实际引擎级差距更大。
- vLLM 计数为 V1 引擎（0.8.4 默认）；未对照 V0。
- 温度 0.01 双侧相同但非严格 greedy；分叉请求已归档原始 token IDs。

## 8. 复现命令

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B bench_vs_vllm.py \
  --json-out docs/kernel_notes/results/vs_vllm_ab.json

# 单测（CPU）
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -m unittest tests.test_bench_vs_vllm
```
