# Grouped W4A16 decode 带宽利用率 microbenchmark（最终报告 §5 第一项）

日期：2026-08-30
任务来源：`docs/kernel_notes/qwen3_moe_final_report.md` §5 第 1 项
对象：`cutlass_grouped_w4a16`（v3）/ `cutlass_grouped_w4a16_down`（v1），
SM80 CuTe，kBlockM=64、kBlockN=128、kBlockK=128、128 线程/CTA
结论状态：**确认最终报告的预测——grouped expert GEMM 是 decode step
最大的单一耗时块；kernel 带宽利用率存在 ~8–10% 的结构性天花板。**

## 1. 方法

- 扩展 `benchmarks/kernel_bench/bench_moe_grouped_w4a16.py`：
  - 新增 `grouped_w4a16_useful_bytes()`（活跃 expert 的 qweight/qzeros/
    scales/g_idx + 激活读写，predequantized 消融单独核算）；
  - 新增进程内实测读带宽标尺（16GB fp16 sum-reduce，3 预热 + 10 次取
    最优）：本次 gate_up/down 运行实测 **1520 / 1522 GB/s**；
  - 结果新增 `bandwidth_gb_per_s`、`bandwidth_pct_of_achieved_read`、
    `useful_bytes`、`active_weight_bytes`。
- 矩阵：T ∈ {1,2,4,8,16,32,64,128,256,512} × uniform 路由 × 两个投影
  （gate_up: K=2048→N=768；down: K=768→N=2048），assignments=8T，
  warmup 20 / bench 100，CUDA events。每 case 先过 grouped 参照
  （`assert_close`，atol=rtol=2e-2）再计时。
- 注意：模型路径 `cutlass_grouped_w4a16_expert` 对 gate/up 是**两次**
  独立 grouped 调用 + swiglu + down；本 bench 的 "gate_up" case 是单次
  调用，换算模型耗时需乘 2。

## 2. 环境

```text
GPU          NVIDIA A800 80GB PCIe（108 SM）
Python/Torch 3.12.3 / 2.5.1+cu124
解释器        /root/miniconda3/bin/python
标尺          1520/1522 GB/s（进程内实测，见上）
原始数据      results/moe_grouped_w4a16_decode_{gate_up,down}_a800_20260830.json
```

## 3. 结果（grouped 相，p50）

| T | 活跃expert | M_e(max) | gate_up | down |
| --- | --- | --- | --- | --- |
| 1 | 8 | 1 | 229µs，29.0GB/s，**1.9%** | 100µs，65.8GB/s，4.3% |
| 2 | 16 | 1 | 230µs，57.8GB/s，3.8% | 136µs，97.0GB/s，6.4% |
| 4 | 29 | 2 | 236µs，102.3GB/s，6.7% | 218µs，109.8GB/s，7.2% |
| 8 | 48 | 3 | 340µs，117.5GB/s，7.7% | 350µs，112.7GB/s，7.4% |
| 16 | 84 | 4 | 651µs，107.6GB/s，7.1% | 564µs，123.3GB/s，8.1% |
| 64 | 126 | 8 | 818µs，126.6GB/s，8.3% | 820µs，129.1GB/s，8.5% |
| 512 | 128 | 43 | 965µs，133.7GB/s，8.8% | 841µs，152.7GB/s，10.0% |

per_expert 消融（逐 expert 调 dense kernel）：0.2–0.5%，比 grouped 差
10–50 倍——grouped 架构选择正确，问题在 kernel 内部。

## 4. 两个结构性发现

1. **T=1→2 延迟完全平坦（gate_up 229→230µs）而搬运字节翻倍**：8 个
   expert × 6 CTA = 48 CTA 只占 108 SM 的 44%，kernel 处于延迟受限
   区（每 CTA 串行流送自己的权重 tile，DRAM 带宽远未打满）。
2. **从 T=4 起带宽钉在 ~110–150GB/s（7–10%）不再增长**：此时 CTA 数
   已饱和（T≥16 时 >500 CTA），说明瓶颈不是并行度而是**每 CTA 的
   访存流水**（K-loop 依赖加载、无 cp.async 双缓冲、反量化串行等
   待验证的候选）。这是 ~8% 结构性天花板的直接证据。

## 5. decode step 归因（b4，T=4）

- 模型每层 expert GEMM ≈ 2×gate_up(236µs) + down(218µs) ≈ **690µs**，
  加 swiglu/dispatch/combine；×48 层 ≈ **33ms**，占实测 76ms decode
  forward 的 ~43%——最大单一耗时块，最终报告的预测被证实。
- roofline 对照：同样字节在 80% 可达带宽下 ≈ 60µs/层 ≈ 2.9ms/步；
  即仅此一项的理论改进空间 ≈ 30ms/step（TPOT 76→~46ms）。
- marlin 引擎级标尺（推导，非 kernel 级）：vLLM b4 引擎侧
  ~10–13ms/步 ÷ 48 层 ≈ 0.23ms/整层；mini 仅 expert GEMM
  （0.69ms/层）就是其 3 倍。证据等级：引擎级推导。

## 6. 证据边界

- 带宽百分比的分子是"最小必要字节"模型；若 kernel 存在权重重复读
  取，真实 DRAM 利用率会高于 7–10%（没有 Nsight 计数器无法分辨，
  `ERR_NVGPUCTRPERM`）。两种解释都指向同一优化方向。
- 标尺为 fp16 sum-reduce（PyTorch 可表达的流送上限），非 CUDA
  流送 microbenchmark 的理论极限；量级足以支撑结论。
- uniform 路由的 M_e 有随机波动（M_e max 见表），不影响趋势。
- 仅覆盖 Qwen3-MoE 两个 expert 形状与本卡。

## 7. V4 实验：寄存器分批预取（2026-08-30 追加）

针对 §4.2 的访存流水假设做了最小改造（`cutlass_grouped_w4a16.cu` v4）：
把每线程每迭代 1 条依赖的 32-bit qword 加载改为**先一次性发射整个
K tile 的 16 条独立加载到寄存器、再统一反量化写 smem**。算术逐位不变，
9/9 kernel 单测误差与 v3 完全一致，cudagraph smoke 12/12 通过。

结果（`results/moe_grouped_w4a16_v4_decode_*.json`）：

```text
gate_up:  T=1..512 延迟 1.00–1.24x，带宽 8% → 9–10.3%
down:     T=1..512 延迟 1.01–1.11x，带宽 8% → 9–11.1%
```

**结论：加载 MLP 不是主要瓶颈，40% 目标未达成。** 两个补充证据修正
了 §4.2 的归因：

1. **predequantized 消融**（4 倍权重字节、同一 MMA 引擎、无反量化
   ALU）只慢 1.27–1.62x（T=1/4/16/64）——若纯 DRAM-bound 应 ~4x，
   若纯 MMA-bound 应 ~1.0x。实际处于混合区：**没有任何资源接近饱和**。
2. **利用率核算**：有效 FLOPs 利用率 ~0.6%；kBlockM=64 对 M_e≈1 的
   decode 有 8 倍 M 向浪费，折算 MMA 引擎（`cute::cooperative_gemm`，
   CuTe 参考级实现）约为 tensor 峰值的 ~5%；DRAM 侧 ~10%。

修正后的模型：kernel 是**反量化 ALU、参考级 MMA、访存延迟三段串联、
互不重叠**的混合低效；V4 只改善了访存段。

## 8. V5 实验：decode 专用 16 行 M tile（2026-08-30 追加）

把 M tile 模板化：`assignments ≤ 2048`（128 experts 下平均 M_e ≤ 16）
时用 **kBlockM=16**（MMA atom 排布 `Layout<1,4,1>`、`Tile<16,32,16>`，
线程数仍 128），否则保持 64；metadata kernel 与主 kernel 用同一 tile
计数。M16 期间踩过一个坑并修复：atom 排布的 stride 必须构成紧凑双射
（`(1,4):(1,2)` 的 co-index 是 {0,2,4,6}，线程→槽位映射错乱导致大面
积错误；`(1,4):(1,1)` 正确）。

正确性：kernel 单测 10/10（新增 2100 行跨阈值用例锁住 M64 路径），
误差与 v4 逐位相同；cudagraph smoke 12/12、split logits 误差 0；
minivllm 推荐组合 smoke 通过。

结果（`results/moe_grouped_w4a16_v5_decode_*.json`，v4→v5）：

```text
gate_up:  T=1..256  1.17–1.79x，带宽 8–9% → 11–15%；T=512（M64）1.00x 不变
down:     T=1..256  1.03–1.53x，带宽 8–10% → 8–14%；T=512（M64）1.00x 不变
b4 step 级：decode forward 75.7 → 62.6ms（1.21x），TPOT 76.6 → 63.7ms
            （results/step_phase_profile_b4_grouped_v5_a800_20260830.json）
```

从 v3 累计：b4 每层 expert GEMM 690µs → 495µs；decode step 76.6 →
63.7ms。带宽仍只有 ~11–15%——MMA 引擎（`cooperative_gemm`）仍是下一
个主要杠杆，与 §7 结论一致。

## 9. 下一步（按 V5 后的证据重排）

1. **替换 MMA 引擎**：`cooperative_gemm` 是参考实现；换成 warp-tiled
   主循环（cp.async 多级流水 + 高效 MMA）是把带宽抬向 40%+ 的真正
   杠杆，V4/V5 数据证明加载与 tile 优化均无此量级效果。
2. **反量化与 MMA 重叠**：双缓冲 smem（需动态 smem opt-in，当前静态
   48KB 已到上限）。
3. gate/up 两次 grouped 调用合并（`gate_up_swiglu` 原型已在库）。
4. 小 T 区占用（更细 N 切分或 K-split）。
5. 之后用同一方法测 dense W4A16 小 M 路径。

## 10. V6：手写 warp-tiled 主循环替换 cooperative_gemm（2026-08-31）

架构（照 `CUTLASS/examples/cute/tutorial/sgemm_sm80.cu` 模板）：

- `Swizzle<3,3,3>` 的 K-major 操作数 tile 进**动态 smem**（+opt-in），
  消除 128 半宽行的 LDSM bank 冲突；
- `make_tiled_copy_A/B` + `SM75_U32x4/U32x2_LDSM_N` 做 s2r，按 k-atom
  （16 深）预取下一片段后再 MMA（`cute::gemm`）；
- B 权重保留 V4 寄存器暂存，但改为**双缓冲跨迭代**：下一 tile 的
  LDG 在本 tile 的 MMA 期间在飞；
- A 激活在 produce 步 cp.async 发射（对任意 kStages 无竞态）；
- `kStages` 模板参数 1/2/3（env `CUTLASS_MOE_GROUPED_W4A16_STAGES`
  可覆盖，**默认 1**——见消融）；
- M16 warp tile 16×32（Layout 1×4）、M64 32×64（Layout 2×2）。

**Stage 消融**（`results/moe_grouped_w4a16_v6_S{1,2,3}_*.json`，p50）：

```text
gate_up  T=1:  81us@5.4%  | 74us@5.9%  | 59us@7.4%      (S1|S2|S3)
gate_up  T=64: 227us@31.3%| 278us@25.8%| 385us@18.6%
gate_up  T=512:337us@25.1%| 495us@17.1%| 521us@16.2%
down     T=64: 210us@33.8%| 263us@26.9%| 378us@18.8%
```

**S=1 全曲线最优**：MMA 修复后单 stage 已足，S≥2 的 smem 翻倍使占用
减半（M16 36→72KB，4→2 CTA/SM），净损失。这是 v2"双 stage 被否"在
新条件下的复现与解释——占用 > 流水深度（小 tile 场景）。

**结果（S=1 默认，v5→v6）**：gate_up 1.4–2.4x、down 1.7–2.6x；
带宽 **19–34%**（v3 起点 7–10%）。b4 decode forward
**62.6 → 56.1ms**（v3→v6 累计 75.7→56.1 = 1.35x，
`results/step_phase_profile_b4_grouped_v6_a800_20260831.json`）。

**正确性**：kernel 单测 10/10；与 reference 的误差值**逐位等于 v5**
（K 内仍按 k_atom 顺序 fp32 累加，数值等价）；cudagraph smoke 12/12、
split logits 误差 0；minivllm 推荐组合 smoke prefix match 保持；语义
gate 5/5（NLL +0.00341、overlap 0.999743，与历史一致，
`results/qwen3_moe_dense_accuracy_auto_v6_a800_20260831.json`）。

**对照验收**：≥40% 带宽未全达（T=4 约 18–20%，T=64 约 31–34%）；
无任何回退（全曲线优于 v5）✓；step 级 56.1ms vs 目标 ≤45ms 未达
（decode step 其余 ~60% 非 MoE-GEMM 成分未动）。

## 11. 下一步（按 V6 后的证据重排）

1. **40% 缺口的下一刀**：B 生产者（反量化）与 MMA 的同迭代重叠
   （当前 produce 串在 MMA 后）；候选=producer/consumer warp 专门化
   或 k-atom 粒度交叉调度。先以 S1 数据为基线做 A/B。
2. **dense W4A16 小 M**（decode 路由 Triton 路径）：decode step 剩余
   大头之一，用同一 bandwidth 标尺方法测。
3. gate/up 两次 grouped 调用合并（原型在库，需同步 V6 主循环）。
4. `cutlass_grouped_w4a16_gate_up_swiglu.cu` 仍为 V3 内核（bench-only），
   已标注滞后。

## 8. 复现命令

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B benchmarks/kernel_bench/bench_moe_grouped_w4a16.py \
  --tokens 1 2 4 8 16 32 64 128 256 512 --routing uniform \
  --projection gate_up \
  --json-out docs/kernel_notes/results/moe_grouped_w4a16_decode_gate_up_a800_20260830.json
# --projection down 同理

env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -m unittest tests.kernels.test_bench_moe_grouped_w4a16
```
