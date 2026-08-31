# Dense W4A16 decode 带宽利用率：诊断与 grouped 内核 dense 入口（V7 复用）

日期：2026-08-31
任务来源：`moe_grouped_w4a16_decode_bandwidth.md` §12 第 1 项
对象：Qwen3 attention 投影（q: K=2048→N=4096；kv: 2048→512；o: 4096→2048），
`w4a16_gptq_triton`（auto 后端 decode 路由目标）与 `w4a16_gptq_cutlass`（V0
标量内核，prefill 路由目标）
结论状态：**decode dense 路径实测仅 0.2–1.4% 可达带宽，为 b4 step 剩余
最大块（~70%）；把 V7 grouped 内核以 kDense 模板复用为 dense 入口后，
内核级 4.9–16.1x（对 Triton）/ 5.6–9.1x（对 CUTLASS V0）；接入模型
默认 auto 路由后 b4 decode forward 53.4 → 21.1ms（2.53x）；split-K
修复 CTA 饥饿后再至 **15.1ms**（自 v3 起点 5.0x）。全部 gate 通过。**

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

## 6. Split-K：dense 小 M 的 CTA 饥饿修复（2026-08-31 追加）

占比表（§5 后）显示 dense 8.72ms 中 kv 占 3.52ms——N=512 只有 4 个
CTA，每 CTA 串行流送整个 K。修复：**dense 启动增加 split-K 维**
（`blockIdx.y`），每个 split 只算 `K/splits` 段并写入 partials
`[S,M,N]` fp32，新增固定顺序归约 kernel 求和（确定性，保
exact-replay gate；不用 atomicAdd）。

- 内核：K 循环界变为 `k_begin/k_end`；`kDense==false` 时表达式折叠回
  编译期全 K 界（moe 实测 67.6/167.9µs 与改前逐位相同，零扰动）。
  成对展开要求 span 对齐：`K % (splits×256) == 0`（launcher 强制）。
- 策略（`dense_w4a16_split_count`）：目标 ≥96 CTA，2 的幂递增封顶 8；
  M=4 时 q×4、kv×8、o×8；M≥256 自动退回不分裂（M=512 时 M16 行 tile
  已 ≥128 CTA）。env `CUTLASS_GROUPED_W4A16_DENSE_SPLITS` 可强制（A/B
  与测试用）。

**内核级 A/B（同进程，强制 splits=1 → auto）**：

| case | M=4 | 加速 | 带宽 |
| --- | --- | --- | --- |
| q_proj | 49.2 → 33.8µs | 1.45x | 6.0→8.6% |
| kv_proj | 48.1 → 29.7µs | 1.62x | 0.8→1.3% |
| o_proj | 78.8 → 33.8µs | **2.33x** | 3.7→8.7% |

M=64 的 q/o 与 M≥256 全部 1.00x（策略判定不分裂）✓。

**step 级**（`results/step_phase_profile_b4_dense_splitk_a800_20260831.json`）：

```text
b4 decode forward: 21.1 → 15.08 ms (1.40x)
b4 decode step wall: 21.8 → 15.84 ms
dense 块（含归约 kernel）: 8.72 → 2.68 ms (3.3x)
```

- 归约 kernel 开销实测 ~0.48ms/步（192 次启动 × ~2.5µs，graph 内远低于
  eager 估计）；M≤16 三形状收敛到 ~30–34µs 的 eager 公共地板。
- 正确性：单测 22/22（splits=2/8 三形状对照 reference、确定性
  `torch.equal`、策略函数）；cudagraph smoke 12/12；语义 gate 5/5
  （NLL delta -0.008、overlap 0.9998，阈值内）；minivllm prefix match。
- **v3 起点累计：75.7 → 15.1ms（5.0x）**。moe grouped（6.37ms / 41.3%）
  重新成为第一大块。

## 7. dense fp16 直出：dtype cast 清理第一刀（2026-08-31 追加）

占比表显示每层 6 次 `direct_copy` 共 ~1.5ms，其中 4 次是 dense 投影
输出的 `.to(fp16)`。修复：`kOutputHalf` 模板参数让 dense epilogue 直接
存 FP16（`__float2half_rn`，与 `.to(half)` 逐位一致——语义 gate 数字
与改前完全相同证实了这一点）；split 路径用 FP32 实例写 partials、归约
kernel 转 FP16，splits==1 用直出实例。模型侧 `_linear` 的 `.to()` 变
no-op，零模型改动。

- 单测 22/22（误差升至 ~0.002–0.004 = fp16 舍入水平，容差内）；
  moe 实例化不受影响（67.6/167.9µs 逐位不变）。
- step 级（`results/step_kernel_profile_b4_fp16out_a800_20260831.json`）：

```text
b4 decode forward: 15.08 → 14.38 ms
direct_copy: 433 → 242 次/步（-191 = 每层 4 次 dense cast），1469 → 783 µs
"other" 类: 4.07 → 3.34 ms
```

- gate：cudagraph 12/12、语义 5/5（与改前逐位同值）、minivllm prefix
  match。剩余 242 次/步 direct_copy 属 expert 路径（down 输出 cast、
  router_weights.float 等），留待后续。

## 8. 下一步（按证据排序）

1. ~~per-kernel 占比表~~ → `decode_step_kernel_breakdown.md`（split-K 后
   构成见其 §6，router split-K 见其 §7）。
2. ~~dense 小 M CTA 饥饿~~：已完成（§6）。
3. 非 GEMM 开销清理：~~dense fp16 直出~~已完成（§7）；~~router GEMM~~
   已完成（breakdown note §7）；~~metadata 去重 + down fp16 直出~~已
   完成（breakdown note §8，b4 decode forward 至 **13.13ms**）。
   **b4 decode 阶段收口**；剩余直接看 gate/up 合并（下条）或转向
   extend/大 batch。
4. gate/up 两次 grouped 调用合并（moe 块 6.38ms 为现第一大块，41%）。
5. M64 寄存器压力（255 regs）：若 prefill 成为目标再投入。
6. `cutlass_grouped_w4a16_gate_up_swiglu.cu` 仍为 V3 内核（bench-only）。

## 9. 复现命令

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

# split-K A/B（强制不分裂 vs 自动策略）：
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUTLASS_GROUPED_W4A16_DENSE_SPLITS=1 \
  /root/miniconda3/bin/python -B benchmarks/kernel_bench/bench_w4a16.py \
  --case q_proj kv_proj o_proj --m 1 4 16 64 256 512 \
  --dtype float16 --phase grouped_dense --json-out /tmp/dense_split1.json
# 同命令去掉 env 即 auto
```
