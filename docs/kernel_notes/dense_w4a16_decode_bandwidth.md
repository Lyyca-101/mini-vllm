# Dense W4A16 decode 带宽利用率：诊断与 grouped 内核 dense 入口（V7 复用）

日期：2026-08-31
任务来源：`moe_grouped_w4a16_decode_bandwidth.md` §12 第 1 项
对象：Qwen3 attention 投影（q: K=2048→N=4096；kv: 2048→512；o: 4096→2048），
`w4a16_gptq_triton`（auto 后端 decode 路由目标）与 `w4a16_gptq_cutlass`（V0
标量内核，prefill 路由目标）
结论状态：**decode dense 路径实测仅 0.2–1.4% 可达带宽，为 b4 step 剩余
最大块（~70%）；把 V7 grouped 内核以 kDense 模板复用为 dense 入口后，
内核级 4.9–16.1x（对 Triton）/ 5.6–9.1x（对 CUTLASS V0）；接入模型
默认 auto 路由后 b4 decode forward 53.4 → 21.1ms（2.53x），全部
gate 通过。**

## 1. 方法

- `bench_w4a16.py` 对齐 grouped bench 口径（commit 思路同 `c696a9c`）：
  新增 `dense_w4a16_useful_bytes()`（packed 权重 + zeros/scales/g_idx +
  fp16 激活读 + fp32 输出写）与进程内 16GB fp16 sum-reduce 实测标尺
  （本次 1522 GB/s）；结果新增 `bandwidth_gb_per_s`、
  `bandwidth_pct_of_achieved_read`、`useful_bytes`；schema_version 2。
- kernel-only 计时使用 loader 的 `_launch_*` 私有入口（沿用 grouped bench
  先例），跳过逐调用 g_idx 校验的 D2H 同步——公开 wrapper 在非捕获态每
  次调用 `torch.equal` 会带来 ~60µs 的平坦地板（模型 CUDA graph 捕获态
  会跳过该分支，不影响真实路径）。
- codegen 检查：CUTLASS V0 `ptxas -v`（0 stack / 62 regs）；Triton
  PTX dump（0 处 `.local`）。**两侧均无 local-memory/spill 陷阱**——
  与 grouped V7 的发现不同，dense 慢是结构性的。

## 2. Baseline 诊断（`results/dense_w4a16_decode_bw_a800_20260831.json`）

| case | Triton M=4 | 带宽 | CUTLASS V0 M=4 | 带宽 |
| --- | --- | --- | --- | --- |
| q_proj | 214µs | 1.4% | 312µs | 0.9% |
| kv_proj | 213µs | 0.2% | 308µs | 0.1% |
| o_proj | 379µs | 0.8% | 610µs | 0.5% |

三个结构性观察：

1. **Triton 小 M 时间与 N 无关、与 K 成正比**（q/kv 同 K 同 ~214µs，
   o_proj K 翻倍 → 379µs）：BLOCK_K=32 的 K 循环是串行延迟链
   （~3.3µs/迭代），且每个 nibble 重复 8 次 int32 word 加载。
2. CUTLASS V0 无 tensor core、无流水（"correctness-first" 注释自证），
   仅在大 M 靠 tile 复用反超（M=512 时 2.5–2.9x 于 Triton）——与
   auto 阈值路由的既有结论一致。
3. b4（M=4）每层 q+k+v+o ≈ 1.02ms × 48 层 ≈ **~49ms 级别的 step 占比
   来源**（与 V7 后 step=53.4ms、expert GEMM 仅 9.7ms 的账目吻合，
   融合 qkv 布局下略低）。

## 3. 修复：grouped 内核的 dense 入口

dense GEMM = 单 expert 的 grouped GEMM。`cutlass_grouped_w4a16.cu` 新增
`kDense` 模板参数：跳过 expert-offset metadata kernel 与二分搜索
（grid 恰为 `cdiv(M,kBlockM)×kNTiles`），mainloop/staging/tiling 与
grouped 完全共享；三个 attention shape 均满足既有约束（K%256==0、
N%128==0、group=128、M16/M64 阈值同 2048）。新增链路：

```text
kernel      grouped_w4a16_kernel<kDense=true,...> + dense extern "C" launcher
wrapper     grouped_w4a16_dense(x, qweight, qzeros, scales, g_idx)
bench       --phase grouped_dense（仅限 attention cases）
tests       tests/kernels/test_cutlass_grouped_w4a16.py +6（16/16 通过，
            max_error ~1e-3，与 grouped 同量级）
```

非 dense 实例的寄存器/stack 与提交版逐项相同（M16 127 / M64 255，
0 spill）；重建提交版与 dense 版在同机器状态下 grouped bench 数字
一致——**grouped 路径零扰动**（跨时段对比存在 ~±10% 机器漂移，本次
以同进程重建 A/B 排除）。

## 4. 结果（同进程三方 A/B，p50，`results/dense_w4a16_grouped_dense_a800_20260831.json`）

| case | M | Triton | CUTLASS V0 | grouped dense | 对 Triton | 对 V0 |
| --- | --- | --- | --- | --- | --- | --- |
| q_proj | 1 | 214.0 | 310.3 | **44.0** @6.6% | 4.9x | 7.0x |
| q_proj | 4 | 214.0 | 312.3 | **44.0** @6.7% | 4.9x | 7.1x |
| q_proj | 64 | 516.1 | 336.9 | **53.2** @7.0% | 9.7x | 6.3x |
| q_proj | 512 | 3003.9 | 1042.4 | **186.4** @5.2% | 16.1x | 5.6x |
| kv_proj | 1 | 213.0 | 307.2 | **43.0** @0.9% | 5.0x | 7.1x |
| kv_proj | 4 | 214.0 | 309.2 | **43.0** @0.9% | 5.0x | 7.2x |
| o_proj | 1 | 383.0 | 610.3 | **71.7** @4.0% | 5.3x | 8.5x |
| o_proj | 4 | 378.9 | 610.3 | **71.7** @4.0% | 5.3x | 8.5x |
| o_proj | 512 | 3151.9 | 1272.3 | **195.6** @4.3% | 16.1x | 6.5x |

- b4 场景（M=4）每层投影 1019µs → 202µs（q 44 + k 43 + v 43 + o 72）；
  **48 层若接入模型预期省 ~39ms**（step 53.4 → ~15ms 量级的理论上限，
  未计入 attention/norm 等其余成分）。
- 带宽百分比仍只有 0.9–7%：dense 单投影 CTA 数少（kv_proj N=512 →
  仅 4 个 CTA），每 CTA ~38µs 的 K 串行流送地板主导——与 MoE 侧
  T=1 的延迟受限区同构。

## 5. 模型接入与 step 级结果（2026-08-31 追加）

接入面比预想小：模型用的是**分离的 q/k/v 投影**（非融合 qkv），四个
dense 形状全部已被 dense 入口覆盖，**(2048,5120) 实例化并不需要**。

- 路由：`qwen3_moe_cutlass.py` 新增 `GROUPED_DENSE_SHAPES`；`auto`
  对三个 attention 形状**全 M** 返回 `"grouped"`（内核级全曲线占优，
  `AUTO_CUTLASS_MIN_M` 阈值对这三个形状退役，其他形状仍走原阈值）；
  显式 `triton`/`cutlass` 保留作 A/B；config 与各 CLI 接受 `grouped`。
- 验证（全部通过）：
  - 模型路由单测 76/76（含新增 grouped 路由/接受用例，阈值用例改写）；
  - cudagraph smoke 12/12（`--quant-gemm-backend auto`，logits 误差 0，
    `results/qwen3_moe_cudagraph_grouped_dense_a800_20260831.json`）；
  - 语义 gate 5/5：NLL delta ≈0、route overlap 1.000000——比 Triton
    路径（0.00341 / 0.9997）更贴近 fp16 reference，因 dense 全 M 均为
    fp32 累加（`results/qwen3_moe_dense_accuracy_auto_grouped_dense_a800_20260831.json`）；
  - minivllm 推荐组合 smoke prefix match 保持。
- **step 级**（`results/step_phase_profile_b4_grouped_dense_a800_20260831.json`）：

```text
b4 decode forward p50:  53.4 → 21.1 ms  (2.53x)
b4 decode step wall:    ~54  → 21.8 ms
b4 extend forward p50: 298.9 → 185.7 ms (1.61x)
宿主相位合计 <0.5ms —— step 仍完全 kernel-bound
```

- 实测省 32.3ms，略低于内核级预估 ~39ms（q/kv/o 换算未计入逐 launch
  旁路与剩余成分的叠加）；自 v3 起点 decode forward 累计
  **75.7 → 21.1ms（3.6x）**。
- 与 upstream vLLM 的新鲜对照待 AutoDL 环境（本机无 qwen-vllm venv）；
  旧档 `vs_vllm_ab.md` 的比例不外推。

## 6. 下一步（按证据排序）

1. ~~**per-kernel 占比表**~~：已完成，见 `decode_step_kernel_breakdown.md`
   ——21.4ms 逐算子闭合：dense 8.7ms（40.8%，其中 kv 3.5ms CTA 饥饿
   最深）、moe 6.4ms、router GEMM 1.5ms、dtype 拷贝 1.5ms、metadata
   冗余 0.68ms。下一优先为 dense K-split/窄 N tile。
2. **dense 小 M 的 CTA 饥饿**：K-split（split-K + 归约）或更窄 N tile
  （kBlockN=64/32）把每投影 CTA 数抬到 >108；kv_proj 43µs 仍只有
  0.9% 带宽（4 CTA），q_proj 44µs 6.7%（32 CTA）。
3. router GEMM / dtype cast / metadata 去重（见占比表 §4，各 ~1.5ms
   量级的非 GEMM 开销）。
4. gate/up 两次 grouped 调用合并（原型在库，需同步 V7 主循环）。
5. M64 寄存器压力（255 regs）：若 prefill 成为目标再投入。
6. `cutlass_grouped_w4a16_gate_up_swiglu.cu` 仍为 V3 内核（bench-only）。

## 7. 复现命令

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B benchmarks/kernel_bench/bench_w4a16.py \
  --case q_proj kv_proj o_proj --m 1 2 4 8 16 32 64 128 256 512 \
  --dtype float16 --phase triton cutlass grouped_dense \
  --json-out docs/kernel_notes/results/dense_w4a16_grouped_dense_a800_20260831.json

env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -m unittest tests.kernels.test_cutlass_grouped_w4a16
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -m unittest tests.kernels.test_bench_w4a16

# 模型接入验证（auto 默认即路由 grouped dense）：
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B scripts/run_qwen3_moe_cudagraph_smoke.py \
  --quant-gemm-backend auto /opt/models/Qwen3-30B-A3B-GPTQ-Int4
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B scripts/evaluate_qwen3_moe_dense_accuracy.py \
  --candidate-backend auto /opt/models/Qwen3-30B-A3B-GPTQ-Int4
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B scripts/profile_step_phases.py \
  --json-out docs/kernel_notes/results/step_phase_profile_b4_grouped_dense.json \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4
```
