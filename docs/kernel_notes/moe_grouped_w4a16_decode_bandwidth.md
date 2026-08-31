# Grouped W4A16 decode 带宽利用率 microbenchmark（最终报告 §5 第一项）

日期：2026-08-30
任务来源：`docs/kernel_notes/qwen3_moe_final_report.md` §5 第 1 项
对象：`cutlass_grouped_w4a16`（v3）/ `cutlass_grouped_w4a16_down`（v1），
SM80 CuTe，kBlockM=64、kBlockN=128、kBlockK=128、128 线程/CTA
结论状态：**v3 诊断带宽 7–10%；v5 引入 M16 tile、v6 重写 MMA 主循环、
v7 修复 local-memory staging 后，decode 区带宽 25–45%，T=64 双投影
跨过 40% 线；expert GEMM 占 b4 decode step 的比例从 ~43% 降至 ~18%。**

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

## 11. V7：真寄存器 staging——local memory 修复（2026-08-31 追加）

任务来源是旧 §11 第 1 项（B 生产者与 MMA 同迭代重叠），但结论走向了
另一个方向：**三个重叠变体全部回退，真正的瓶颈是 V4 以来"寄存器暂存"
从未真正进过寄存器。**

### 11.1 三个阴性尝试（A/B 对 v6 S1）

1. **half-tile(64) 双 pipe + produce 整体前置**：smem 足迹与 V6 相同
   （两个 64 深 pipe = 一个 128 深 stage），下一 half 的权重 LDG、
   activation cp.async、dequant 在本 half 的 LDSM/MMA 之前发射且中间
   无 barrier。全曲线 0.76–1.06x，down 最差 -24%，仅 T=1/4 微升。
2. **同上 + 3 深寄存器 staging**（LDG 使用距离恢复到 1.5 个 V6 整
   tile）：与 1 几乎逐点相同 → 排除"LDG 使用距离不足"假设。
3. **k-atom 粒度 chunk 交错**：下一 half 的反量化按 k-atom 对齐切成
   4 块，穿插在本 half 的 HMMA 发射之间（每 warp 指令流内混排 FP32
   与 tensor 指令）。0.74–0.90x，均匀回退且最差。

归因：V6 相位结构下 4 CTA/SM 天然处于不同相位，跨 CTA 已经把 FP32 与
tensor 两类 pipe 填满；CTA 内重叠的所有变体只增加 2× 循环开销与
STS/LDSM 争用，而 loop-top barrier 每个 half 都把 warp 重新对齐，
"produce 前置"并不产生假设中的 warp 间漂移。**旧 §11 第 1 项的两个
候选机制（warp 专门化除外）被 A/B 证伪。**

### 11.2 转折：ptxas 揭示 staging 一直在 local memory

`nvcc --ptxas-options=-v` 显示 v6 内核带 **144B stack frame**：
staging 数组用运行时 `tile % 2` 索引，`staged_qwords[2][16]` 被整体
降级到 local memory——V4 的"寄存器分批预取"自始至终是 L1 读写，每个
tile 的反量化都要先经 L1 取回 16 个源词。这也解释了 V4/V5 访存侧
改造收益有限的现象。

### 11.3 V7 实现

- 主循环按 K tile 奇偶**成对展开**，两个 staging buffer 的索引成为
  编译期字面量，数组留在真寄存器：ptxas stack frame 144B→**0**、
  0 spill；M16 127 regs（v6 为 122，保住 4 CTA/SM）；M64 255 regs
  （v6 的 177 已把它限制在 2 CTA/SM，占用不变）。
- 相位结构、swizzle、LDSM、MMA 与数值路径和 V6 完全一致；移除
  kStages 模板与 `CUTLASS_MOE_GROUPED_W4A16_STAGES` env override
  （S=1 消融已定论，成对展开只对单 smem stage 精确）。
- loader 扩展名 v6→v7 强制干净 JIT 重建。

### 11.4 结果（v6 S1 → v7，p50，`results/moe_grouped_w4a16_v7_decode_*.json`）

| 投影 | T | v6 S1 µs | v7 µs | 加速 | 带宽利用率 |
| --- | --- | --- | --- | --- | --- |
| gate_up | 1 | 81 | 59 | 1.36x | 5.4→7.4% |
| gate_up | 4 | 94 | 63 | 1.48x | 18.0→24.9% |
| gate_up | 16 | 196 | 137 | 1.43x | 23.0→33.6% |
| gate_up | 64 | 227 | 155 | 1.47x | 31.3→**44.6%** |
| gate_up | 256 | 308 | 222 | 1.39x | 24.9→34.7% |
| gate_up | 512 (M64) | 337 | 291 | 1.16x | 25.1→29.1% |
| down | 1 | 44 | 37 | 1.19x | 9.8→11.8% |
| down | 4 | 85 | 57 | 1.48x | 19.9→27.2% |
| down | 16 | 152 | 117 | 1.30x | 29.4→39.2% |
| down | 64 | 210 | 157 | 1.34x | 33.8→**44.5%** |
| down | 256 | 285 | 216 | 1.32x | 27.0→35.4% |
| down | 512 (M64) | 335 | 297 | 1.13x | 25.1→28.3% |

T=2/8/32/128 见 JSON，趋势相同；v3 起点为 7–10%，v5 为 11–15%。

- **T=64 两个投影带宽均跨过 40% 验收线**；全曲线无回退 ✓；
  T=1 延迟区（48 CTA）仍只有 7–12%，属延迟受限而非带宽。
- M64（255 regs）增益最小（1.13–1.16x），寄存器上限压缩调度；
  decode 主路径 M16 是主要受益者（1.30–1.48x）。

### 11.5 正确性与 step 级影响

- 内核单测 10/10（误差与 v6 同量级）；cudagraph smoke 12/12
  （含 heterogeneous split）；minivllm 推荐组合 smoke prefix match
  保持；语义 gate 5/5：NLL +0.00341、overlap 0.999743——与 v6
  完全一致（数值路径未动，
  `results/qwen3_moe_dense_accuracy_auto_v7_a800_20260831.json`）。
- b4 decode forward **56.1 → 53.4ms**
  （`results/step_phase_profile_b4_grouped_v7_a800_20260831.json`），
  与内核级换算吻合：T=4 每层 expert GEMM 273→203µs，×48 层预期省
  ~3.4ms，实测 -2.7ms；extend forward 309.8→298.9ms。
- **expert GEMM 占 b4 step 的比例从 v3 的 ~43% 降至 ~18%**
  （9.7/53.4ms），不再是最大单一耗时块。

## 12. 下一步（按 V7 后的证据重排）

1. ~~**dense W4A16 小 M 路径**（decode 走 auto→Triton）~~：已完成，
   见 `dense_w4a16_decode_bandwidth.md`——decode dense 实测 0.2–1.4%
   带宽（b4 step 剩余最大块），V7 grouped 内核以 kDense 模板复用为
   dense 入口后内核级 4.9–16.1x；待模型接入兑现 ~39ms/step。
2. **per-kernel 占比表**：expert GEMM 只剩 18%，需要 step 级逐算子
   分解来定位下一个最大块（norm/RoPE/router/dispatch/combine/
   swiglu/dense 投影）。
3. gate/up 两次 grouped 调用合并（原型在库，需同步 V7 主循环）。
4. M64 寄存器压力（255 regs）：若 prefill 成为目标再投入。
5. `cutlass_grouped_w4a16_gate_up_swiglu.cu` 仍为 V3 内核（bench-only）。

## 8. 复现命令

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B benchmarks/kernel_bench/bench_moe_grouped_w4a16.py \
  --tokens 1 2 4 8 16 32 64 128 256 512 --routing uniform \
  --projection gate_up \
  --json-out docs/kernel_notes/results/moe_grouped_w4a16_decode_gate_up_a800_20260830.json
# --projection down 同理；v7 结果文件为 moe_grouped_w4a16_v7_decode_*.json

env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -m unittest tests.kernels.test_bench_moe_grouped_w4a16

# V7 寄存器验证（stack frame 必须为 0，M16 127 regs / M64 255 regs）：
nvcc -O3 -std=c++17 -gencode arch=compute_80,code=sm_80 \
  --ptxas-options=-v -c kernels/moe/cutlass_grouped_w4a16.cu \
  -I/root/CUTLASS/include -o /tmp/grouped_v7.o
```
