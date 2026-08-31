# b4 decode step per-kernel 占比表（V7 + grouped dense 接入后）

日期：2026-08-31
任务来源：`dense_w4a16_decode_bandwidth.md` §6 第 1 项
工具：新脚本 `scripts/profile_step_kernels.py`（torch profiler 的
CUPTI kernel activity 计时；Nsight Compute 计数器在本容器不可用
`ERR_NVGPUCTRPERM`，但 activity 记录不受限，CUDA graph replay 的
kernel 亦可见）
结论状态：**21.4ms 的构成已逐算子闭合（vs 相位剖分 21.1ms，误差 ~1%）。
dense W4A16 升为第一大块（8.7ms / 40.8%）；原 ~2ms 账目缺口解开为
router GEMM 1.5ms + dtype 拷贝 1.5ms + dispatch 管线 0.4ms。**

## 1. 方法

- 与 `profile_step_phases.py` 相同的推荐组合与 b4 工作负载
  （4×128 prompt、32 步 decode、graph 开启）；
- warmup 与 extend step 不进 profiler 窗口（extend kernel 不进分子
  也不进分母），窗口内 31 个 decode step，按步均摊；
- 按 kernel 名聚合 device self time，类别映射与 top-k 见脚本；
- 原始数据：`results/step_kernel_profile_b4_a800_20260831.json`。

## 2. 类别占比（每步，µs）

| 类别 | µs/步 | 占比 | 说明 |
| --- | --- | --- | --- |
| dense_grouped_w4a16 | 8721 | 40.8% | q 1792 + kv 3519 + o 3410 |
| moe_grouped_w4a16 | 6368 | 29.8% | gate/up 5250 + down 1118 |
| other | 4011 | 18.8% | 见 §3 逐项拆解 |
| moe_metadata | 683 | 3.2% | 每层 3 次冗余重算 |
| attention | 569 | 2.7% | flash splitkv 354 + splitkv combine 215 |
| moe_router | 276 | 1.3% | softmax/topk（GEMM 在 other） |
| rms_norm | 243 | 1.1% | |
| moe_combine | 171 | 0.8% | |
| qk_norm_rope | 138 | 0.6% | |
| kv_cache_write | 95 | 0.4% | |
| moe_swiglu | 93 | 0.4% | |
| memcpy | 18 | 0.1% | |
| **合计** | **21387** | **100%** | vs 相位剖分 forward 21.1ms ✓ |

（勘误：首版把 `flash_fwd_splitkv_combine_kernel` 误归入 moe_combine
——泛化的 "combine" 关键词先命中；已改为只匹配 `moe_combine_kernel`
并从同一份原始 kernel 行重新聚合成上表。注意力合计因此从 354µs 修正
为 569µs。）

单发核对（in-step vs 独立 bench）：q 37.3 vs 44µs、kv 36.6 vs 43、
o 71.0 vs 72、gate_up 54.7 vs 63.5、down 23.3 vs 57（L2 热/并发差异，
量级一致，无异常）。

## 3. "other" 4.0ms 的拆解（账目缺口的答案）

| kernel | µs/步 | 归因 |
| --- | --- | --- |
| CUTLASS Gemm `MmaMultistage<64,128,32>` ×48 | 1535 | **router 投影 GEMM**（已对上 `cutlass_moe_router.cu` 的 GemmShape）；[4,2048]@[2048,128] 的小 GEMM，32µs/层纯延迟 |
| `direct_copy` elementwise ×288+×145 | 1468 | dtype/布局转换：每层 6 次（`_linear` 的 `.to(fp16)`×4、expert_outputs cast、router_weights.float 等） |
| ampere fp16 GEMM ×1 | 360 | LM head（622MB fp16 权重一次流送 ≈1.7TB/s，接近标尺——健康） |
| triton_ ×5 | 173 | sampler |
| route_position / block_prefix / block_histogram / hidden_scatter | ~370 | dispatch/combine 管线 |

## 4. 发现与下一步（按表重排）

**注意力为什么这么小（569µs / 2.7%）**：b4/160-token 上下文的 decode
attention 每层只需读 2(K+V)×4(kv heads)×160(ctx)×128(dim)×2B ≈
327KB KV cache，48 层合计 ~16MB——是每步权重流送（dense ~1.4GB +
expert ~4.3GB）的 **0.3%**；GQA 又把 KV 头数砍到查询头的 1/8。此时
注意力是延迟受限的小 kernel，不是带宽或算力矛盾。它会随上下文线性
变大：8K 上下文时 KV/步 ~1.6GB（~1ms+ 量级），32K 时开始值得投入
——与 TODO"是否投入 Paged Decode Attention 由整网 profiling 决定"的
判据一致，当前数据说不优先。

1. **dense CTA 饥饿升为第一优先**：8.72ms 块中 kv 投影占 3.52ms
   （36.6µs×96 次，N=512→仅 4 CTA）、q 1.79ms（32 CTA）。K-split
   （split-K+归约）或窄 N tile（kBlockN=64/32）把每投影 CTA 数抬上
   108 SM；理论空间：kv 3.5ms→<0.5ms。
2. **router GEMM**：fp16 [4,2048]@[2048,128]，64×128 tile 的 CUTLASS
   device GEMM 每层 32µs 纯延迟（roofline <0.4µs）。候选：小 M 专用
   内核或与 softmax/topk 融合；上限 ~1.5ms/步。
3. **dtype cast 清理**：让 grouped/dense 内核直出 fp16（或 combine 直
   吃 fp32），消灭每层 6 次 `direct_copy`；上限 ~1.5ms/步。
4. **metadata 去重**：gate/up/down 各自重跑 metadata kernel（683µs/步
   3.2%）；staged 入口已支持共享，模型路径尚未使用。
5. gate/up 两次 grouped 调用合并（moe 块 6.4ms 的主要成分，5.25ms）。

## 6. Split-K 后的构成（2026-08-31 追加）

dense split-K 落地后（`dense_w4a16_decode_bandwidth.md` §6），b4
decode forward 21.1 → 15.08ms，构成重排如下
（`results/step_kernel_profile_b4_splitk_a800_20260831.json`，归约
kernel 计入 dense 类）：

| 类别 | µs/步 | 占比 |
| --- | --- | --- |
| moe_grouped_w4a16 | 6374 | 41.3% |
| other | 4072 | 26.4% |
| dense_grouped_w4a16（含 split 归约） | 2682 | 17.4% |
| moe_metadata | 683 | 4.4% |
| attention | 569 | 3.7% |
| 其余 | ~1030 | ~6.7% |

**moe grouped 重新成为第一大块**；剩余杠杆排序见 dense note §7（非
GEMM 开销清理 ~2.5ms、gate/up 合并、M64 寄存器）。

## 7. Router split-K（2026-08-31 追加）

占比表 §3 定位的 router GEMM（CUTLASS 64×128 tile = **单 CTA** 流送
0.5MB 权重/层，32µs/层）与 dense 同款饥饿。修复：T≤4 时改用本仓库的
split-K kernel（8 K 段 × 16 expert 组 = 128 CTA，16 token × 8 expert
线程/block），topk 阶段直接求和 fp32 partials 并回写 fp16 logits。

- **内核 A/B（同进程，CUTLASS → split，p50）**：T=1 37.9→28.7µs
  （1.32x）、T=2 38.9→29.7µs（1.31x）、T=4 38.9→31.7µs（1.23x）；
  T=8 1.00x、T=16 0.76x（激活重读开销反超）→ 阈值定为 4，
  env `CUTLASS_MOE_ROUTER_SPLIT_MAX_T` 可覆盖。
- **step 级**（`results/step_kernel_profile_b4_router_split_a800_20260831.json`）：
  router 相 1535+276 → 663+298µs（1.81→0.96ms）；
  **b4 decode forward 14.38 → 13.51ms**。
- **正确性过程（两课）**：
  1. 首版用未舍入 fp32 做 top-k 选择、写出的却是 fp16 logits——bench
     的 stable-route oracle（ids 必须是 logits 的 top-k）抓到；改为
     选择也用舍入值后 200 种子自洽 0 失败。对 torch reference 的
     id 差异为既有近平局家族（对照：旧路径本身 set_diff 10/200、
     order_only 23/200）。
  2. heterogeneous split 的精确 gate 要求"融合 forward 与图分解的
     router 数值逐位一致"，而任何 T 阈值都会让两侧选到不同 GEMM
     （图在捕获期固化路径）——smoke 现于进程级把 router 钉在
     T 无关的 CUTLASS 内核；split 激活态的 decode 图 6/6 exact
     另档留证
     （`qwen3_moe_cudagraph_router_split_active_decode_evidence_*.json`）。
- 语义 gate 5/5（NLL/overlap 与改前同值）、minivllm prefix match、
  单测 7/7 + bench harness 17/17。

## 8. metadata 去重 + down fp16 直出（2026-08-31 追加）

b4 decode 两项收尾（`results/step_kernel_profile_b4_staged_down_a800_20260831.json`）：

- **metadata 去重**：模型 expert 路径改走 staged 入口（公开的
  `cutlass_grouped_w4a16_gate_up_swiglu_staged`，带全套校验）——gate/up
  共享一次 metadata 构建（`launch_metadata` 参数，同流顺序保证 up 读到
  gate 写的前缀），down 保留自己的（tile 形状不同）。
  metadata 144 → 96 次/步，683 → 467µs。
- **down fp16 直出**：down 实例换用 `kOutputHalf`（与 dense 同机制，
  `__float2half_rn` 逐位等于被替换的 `.to(half)`），模型侧
  `expert_outputs.to()` 变 no-op。direct_copy 242 → 194 次/步，
  783 → 610µs。
- **b4 decode forward 13.51 → 13.13ms**（step wall 13.89ms）；
  自 v3 起点 75.7 → 13.13ms = **5.76x**，本日 53.4 → 13.13 = 4.07x。
- 验证：单测 31/31（down/expert 期望按 fp16 舍入对齐）、gate_up 回归
  逐位不变（67.6µs）、cudagraph 12/12、语义 gate 5/5（NLL/overlap 与
  改前同值）、minivllm prefix match。
- **b4 decode 阶段在此收口**：剩余构成为 moe grouped 6.36ms（47%）/
  dense 2.67 / other 1.61 / router 0.96；extend（prefill）侧已开新线
  `extend_kernel_breakdown.md`（194ms = 88.7ms kernel + 54% 发射间隙），
  大 batch 曲线另列。

## 9. 复现命令

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B scripts/profile_step_kernels.py \
  --json-out docs/kernel_notes/results/step_kernel_profile_b4.json \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4

env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -m unittest tests.test_profile_step_kernels
```
