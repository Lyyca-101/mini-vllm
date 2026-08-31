# Dense W4A16 decode 带宽利用率：诊断与 grouped 内核 dense 入口（V7 复用）

日期：2026-08-31
任务来源：`moe_grouped_w4a16_decode_bandwidth.md` §12 第 1 项
对象：Qwen3 attention 投影（q: K=2048→N=4096；kv: 2048→512；o: 4096→2048），
`w4a16_gptq_triton`（auto 后端 decode 路由目标）与 `w4a16_gptq_cutlass`（V0
标量内核，prefill 路由目标）
结论状态：**decode dense 路径实测仅 0.2–1.4% 可达带宽，为 b4 step 剩余
最大块（~70%）；把 V7 grouped 内核以 kDense 模板复用为 dense 入口后，
内核级 4.9–16.1x（对 Triton）/ 5.6–9.1x（对 CUTLASS V0），全曲线无回退。**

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

## 5. 下一步（按证据排序）

1. **接入模型路径**（本线最大剩余价值）：qwen3 dense 投影路由到
   `cutlass_grouped_w4a16_dense`（含融合 qkv 的 (2048,5120) 实例化），
   跑 cudagraph smoke + 语义 gate + b4 相位剖分，兑现 ~39ms/step。
2. **小 M 的 CTA 饥饿**：K-split（split-K + 归约）或更窄 N tile
  （kBlockN=64/32）把每投影 CTA 数抬到 >108；与 MoE 侧 T=1 区同一
  问题域。
3. auto 后端阈值重估：grouped dense 全曲线优于两个旧后端，接入后
   decode/prefill 均可直连（`AUTO_CUTLASS_MIN_M` 可能整体退役）。

## 6. 复现命令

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
```
