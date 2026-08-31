# W4A16 auto backend 形状泛化 sweep（P0.1）

更新日期：2026-08-30
任务来源：`docs/qwen3_moe_cutlass_handoff.md` P0.1
Checkpoint：`/opt/models/Qwen3-30B-A3B-GPTQ-Int4`（TP=1）
结论状态：**8/8 case 与全部 shape class 的验收 gate 通过；未发现阈值重标定需求。**

## 1. 目的

`auto`（dense W4A16 按 `(M,K,N)` 在 CUTLASS/Triton 间路由）此前只在
batch=4/prompt=128 一个 workload 上有正式 3-repeat A/B
（`results/qwen3_moe_w4a16_auto_ab_a800.json`）。本实验按 handoff P0.1 的
矩阵扩展验证，作为"是否把 Qwen3-MoE 默认 dense backend 从 `cutlass` 改为
`auto`"的依据。

## 2. 方法

- Harness：`bench_w4a16_auto_sweep.py`（fresh-process 驱动 `bench.py`，
  单测 `tests/test_bench_w4a16_auto_sweep.py`，30 tests）。
- 矩阵：batch {1,4,16} × prompt {128,512} × output 16，加扩展 case
  batch {1,4} × prompt 2048 × output 64，共 8 case。
- Profile：`flash+triton` / `flash+cutlass` / `flash+auto`；kv write、RMSNorm、
  QK-norm/RoPE 固定 CUTLASS；`--enforce-eager`、warmup、逐 step CUDA 同步。
- 重复：3 repeats，profile 顺序按 `(repeat + case)` 偏移轮换（Latin square，
  每 profile 在每位置恰出现一次）；原始 payload 72 份落盘
  `results/w4a16_auto_sweep_raw/`。
- Gate（按 handoff）：auto TTFT p50 对同 case 最优 prefill backend 回退
  ≤5%；auto TPOT p50 对 Triton 回退 ≤5%；auto 对 Triton 吞吐比逐 case 与
  逐 shape class（按 prompt 长度、按 batch）≥ 1/1.05。

## 3. 环境

```text
GPU          NVIDIA A800 80GB PCIe, driver 590.48.01
Python/Torch 3.12.3 / 2.5.1+cu124 (CUDA 12.4, Triton 3.1.0)
解释器        /root/miniconda3/bin/python
commit       5d12ce89（含未提交的本 harness 文件，git_dirty=true）
seed/温度     20260920 / 1e-5（近 greedy），prompt_source=random
gpu_mem_util 0.5
```

## 4. 结果（每 case 3-repeat 中位数）

| case | profile | TTFT p50 | TPOT p50 | out tok/s |
| --- | --- | ---: | ---: | ---: |
| b1_p128_o16 | triton / cutlass / auto | 316 / 289 / **276** ms | 181 / 216 / **180** ms | 5.27 / 4.54 / **5.37** |
| b1_p512_o16 | 同上 | 596 / 393 / **394** ms | 178 / 215 / **180** ms | 4.89 / 4.43 / **5.17** |
| b4_p128_o16 | 同上 | 596 / 397 / **394** ms | 180 / 221 / **181** ms | 19.40 / 17.27 / **20.55** |
| b4_p512_o16 | 同上 | 1715 / 848 / **851** ms | 180 / 219 / **181** ms | 14.49 / 15.51 / **17.92** |
| b16_p128_o16 | 同上 | 1719 / 850 / **851** ms | 189 / 227 / **191** ms | 56.17 / 60.12 / **68.93** |
| b16_p512_o16 | 同上 | 6290 / 2792 / **2792** ms | 189 / 225 / **186** ms | 28.06 / 41.54 / **45.86** |
| b1_p2048_o64 | 同上 | 1719 / 859 / **856** ms | 178 / 216 / **178** ms | 4.96 / 4.43 / **5.30** |
| b4_p2048_o64 | 同上 | 6324 / 2824 / **2826** ms | 183 / 225 / **186** ms | 14.34 / 15.07 / **17.61** |

auto 相对 Triton 的中位数加速（ttft / tpot / 吞吐）：

```text
b1_p128   1.171x / 1.002x / 1.037x      b16_p128  2.020x / 0.998x / 1.233x
b1_p512   1.506x / 0.975x / 1.043x      b16_p512  2.255x / 1.020x / 1.642x
b4_p128   1.504x / 0.991x / 1.056x      b1_p2048  2.007x / 0.997x / 1.068x
b4_p512   2.015x / 0.994x / 1.237x      b4_p2048  2.241x / 0.983x / 1.228x
```

Gate 判定：8/8 case 三条 gate 全过（TTFT 比值 0.9557–1.0039，TPOT 比值
0.975–1.020，吞吐比 1.019–1.642）；class gate（p128/p512/p2048、b1/b4/b16）
全过。整体 `passed = true`，原始汇总
`results/w4a16_auto_sweep_a800.json`。

## 5. 关键观察

1. **prefill 侧 CUTLASS 随 M 增大优势扩大**（TTFT 1.17x → 2.25x），auto
   在 prompt≥512 时完整捕获该收益（与 cutlass 差 <0.5%）。
2. **b1_p128 上 auto（276ms）快于两个纯 backend**（cutlass 289 / triton
   316）：该 case prefill M=128，auto 的混合路由（q/o→CUTLASS，
   kv→Triton，因 128 < kv 阈值 256）优于任一全局选择。这是
   `AUTO_CUTLASS_MIN_M` 阈值方向正确的直接证据。
3. **decode 侧三个 batch（M=1/4/16）均低于全部阈值**，auto 全路由
   Triton，TPOT 与 Triton 差 -2.5%~+2.0%（gate 边界 5%）。
4. **near-tie token 分叉随 workload 增大而增多**：auto 与 Triton 的
   exact-token 匹配率 b1_p128 3/3、b4_p128 9/12、b16_p128 42/48、
   b16_p512 27/48。与已归档的 near-tie MoE routing 现象一致
   （`qwen3_moe_dense_w4a16_accuracy.md`），属诊断信号而非 gate。
5. **测量噪声**：triton 的 repeat-0 格子在首次出现新 GEMM 形状时含 Triton
   JIT 编译开销（如 b1_p128 r0 TTFT 1359ms vs r1/r2 ≈315ms；仅 triton
   profile 出现，CUTLASS 为预编译 .so，spread 0.6–2.5%）。3 样本中位数对
   单次离群免疫，且 TPOT 各 repeat 稳定（±2ms），gate 结论不受影响。

## 6. 证据边界

- 全部数字为 `--enforce-eager` 下取得（为隔离 backend 变量）；CUDA Graph
  路径与 `auto` 的组合未经本实验验证（decode graph 捕获 batch 下的 auto
  路由固定为按该 M 的选择，需后续 smoke 复验）。
- 仅覆盖 A800、该 checkpoint、TP=1、output 16/64 的短生成；不支持外推到
  其它 GPU、更长输出或 TP>1。
- TPOT 绝对值（~180ms）受 eager launch/dispatch 开销主导（roofline 访存
  下限约 1–3ms/step），本实验不量化该开销，属 P0.2 归因范围。

## 7. 结论与后续

1. P0.1 验收通过：auto 在全部测试形状上同时保住 CUTLASS 的 prefill 收益
   与 Triton 的 decode 优势，无任何 shape 类吞吐回退。
2. 阈值表 `AUTO_CUTLASS_MIN_M` 无需修改，因此按 handoff 规则不强制重跑
   语义/NLL gate。
3. 默认 backend 切换（2026-08-30 已执行）：`Config.quant_gemm_backend`
   默认改为 `None`（未指定），由 model registry 按模型族解析——qwen3_moe
   解析为 `auto`，其余模型保持 `cutlass`，显式传参始终优先。切换前置
   验证：`run_qwen3_moe_cudagraph_smoke.py --quant-gemm-backend auto`
   12/12 case 通过（pure-decode graph replay 与 heterogeneous split 的
   logits/Top-1/KV 误差均为 0），归档
   `docs/qwen3_moe_cudagraph_auto_a800_20260830.json`；切换后 bench.py
   不传旗标的端到端 sanity 确认 `quant_gemm_backend_effective=auto`
   且 b4_p128 吞吐 20.42 tok/s 与本 sweep 的 auto 中位数一致。
4. 下一步进入 P0.2：与官方 vLLM 0.8.4 `gptq_marlin` 的公平 A/B baseline。

## 8. 复现命令

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B bench_w4a16_auto_sweep.py \
  --json-out docs/kernel_notes/results/w4a16_auto_sweep_a800.json

# 单测
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -m unittest tests.test_bench_w4a16_auto_sweep
```
