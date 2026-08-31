# b4/p128 extend（prefill）per-kernel 占比表

日期：2026-08-31
任务来源：`decode_step_kernel_breakdown.md` §8 收口后的转向
工具：`scripts/profile_step_kernels.py --profile-phase extend`（新增：
profiler 窗口只罩住首步 extend，后续 decode 步不计入；decode 模式
复测 13.42ms 与收口值一致，零扰动）
结论状态：**extend 194ms 中只有 88.7ms 是 kernel 执行——54% 是 eager
发射间隙；kernel 部分中 dense 在 M=512 仍走 M16 tile（decode 阈值误伤
prefill）。三个可行动方向按性价比排序见 §4。**

## 1. 方法与环境

与 decode 占比表同一工具与口径（torch profiler kernel activity，
类别映射共用）；b4 × 128-token prompt = 512-token 一步 extend，
extend 步 kernel 时间不除步数（单步）。

```text
GPU / 环境     同 decode 占比表（A800 80GB, torch 2.5.1+cu124）
原始数据       results/step_kernel_profile_b4p128_extend_a800_20260831.json
交叉对照       step_phase_profile_b4_staged_down（extend forward p50 194.0ms）
```

## 2. 构成（单步 extend，µs）

| 类别 | µs | 占比 | 说明 |
| --- | --- | --- | --- |
| moe_grouped_w4a16 | 36058 | 40.7% | gate/up 23953（×96，249µs/发）+ down 12105（×48，252µs/发），M64 路径 |
| dense_grouped_w4a16 | 23965 | 27.0% | q 9476 + o 9909 + kv 4579，**全部 M16 tile** |
| other | 20678 | 23.3% | 见 §3 拆解 |
| memcpy | 3097 | 3.5% | DtoH pinned 2029（×1152！）+ DtoD 488 |
| qk_norm_rope | 1010 | 1.1% | |
| moe_swiglu | 878 | 1.0% | |
| attention | 812 | 0.9% | flash 512-token 因果注意力，不是矛盾 |
| combine/rms/metadata/router/kv | 2192 | 2.5% | router GEMM 1653（CUTLASS 路径，T=512>4 ✓） |
| **kernel 合计** | **88660** | 100% | |
| **发射间隙** | **~105300** | — | forward 194.0 − kernel 88.7（54%）|

## 3. "other" 与间隙的拆解

| 成分 | 量 | 归因 |
| --- | --- | --- |
| bool `reduce_kernel` ×1056 | 7.1ms | 逐调用校验（torch.equal/any：canonical g_idx 等，22 次/层） |
| `Memcpy DtoH (pinned)` ×1297 | 2.3ms | 校验布尔值回读等 host 同步 |
| sort/arange/compare/int elementwise ×1728 | 6.2ms | 部分为校验配套、部分为 dispatch 辅助（归因为推断） |
| 发射间隙 | 105.3ms | extend 无 CUDA graph：48 层 × 每层几十个 eager launch 的提交间隙 |

## 4. 发现与下一步（按性价比排序）

1. ~~**eager 逐调用校验缓存（~12ms，低风险）**~~：已完成（§4.1），
   实际收益远超 kernel 侧估计。
2. ~~**dense 的 M16/M64 阈值重估**~~：已完成（§4.2）。原条目：
   `kDecodeM16MaxAssignments=2048` 是 decode 语义（M_e 小、权重只读
   一次）；dense 的行 tile 随 M 线性增长，M=512 时 32 个行 tile 让每条
   权重列带过 32 次 L2（~5% 带宽）。dense 专属阈值（如 M>64 → M64）
   先用 bench 验证 M64 路径在 M=256/512 的表现（255 regs 压力在列）。
3. **extend 图捕获 / launch 削减（剩余 ~56ms 间隙的正主，大工程）**：
   vLLM 的做法是 prefill 分桶 capture；mini 侧对应物是
   heterogeneous split 的延伸或 chunked-prefill 图。在 1/2 收完后这是
   prefill 线的主工程项。
4. **moe grouped M64 带宽（36.1ms @ ~27%）**：与 decode 侧同内核，
   prefill 时 M_e 较大，V7 的 40%+ 数字正是在 T≥64 测得——需按
   prefill 形状复查（M64 寄存器压力 255）。

### 4.1 校验记忆化结果（2026-08-31 追加）

实现：`kernels/validation_cache.py`——按 (命名空间, data_ptr, numel,
version) + weakref 身份判定"同一活张量只验一次"；`_validate_canonical_
g_idx`（grouped/dense 两处）与 g_idx 范围扫描接入；loader 路径不再
逐消费者取 `expert_offsets` 列表（`require_offsets=False`，offsets 是
引擎自身 dispatch 的输出、其契约由 dispatch 单测覆盖；reference/bench
路径保留全量校验）。

- **过程中抓到一个真 bug**：单一命名空间下，范围扫描通过后会把同 key
  的 canonical 检查也标记为已验证——非 canonical g_idx 逃过拒绝。现有
  拒绝用例逼出，加命名空间隔离修复，并新增回归用例。
- inference_mode 张量无 version 计数：捕获后退化键（身份检查仍防地址
  复用；serving 权重中途不被改写）。
- 结果（`results/step_phase_profile_b4_valcache_*.json` +
   `step_kernel_profile_b4p128_extend_valcache_*.json`）：

```text
extend forward: 194.0 → 133.9 ms  (-60.1ms, 1.45x)
  发射间隙:     105.3 → 55.8 ms  （同步消除解开了 eager 流水，远超
                              kernel 侧 -10.6ms 的直接账目）
  校验族 kernel: bool reduce 7.1→1.7ms, DtoH 2.3→1.0ms
decode forward: 13.13 ms 不变（图路径本就跳过校验，零扰动）
```

- gate：cudagraph 12/12、语义 5/5（NLL/overlap 与基线同值）、
  minivllm prefix match、校验单测 6/6 + 内核套件 41/41。

### 4.2 dense M16/M64 形状感知阈值（2026-08-31 追加）

A/B（env 强制 M16 vs M64，12 个测点）显示交叉点是**形状依赖**的：
q/o（宽 N，32/16 个列 tile）在 M≥128/256 时 M64 胜（q@512 1.47x）；
kv（4 个列 tile）全场 M16 胜——它的行 tile 是唯一并行度。规则
`ceil(M/64) × kNTiles ≥ 48` 切 M64，与全部 12 个测点一致，且 decode
（M≤16）天然全落 M16 侧。`CUTLASS_GROUPED_W4A16_DENSE_M16_MAX` 保留
为强制 A/B；Python split 策略镜像同一规则。

- **tile 路径本身逐位一致**（M16 vs M64 的 K 累加顺序相同，M=512
  `torch.equal` 验证）；语义 gate 的 NLL 从 -0.00824 移到 +0.00106
  的原因是镜像策略在 gate 的中等 M prefill 下对 o_proj 启用了
  split-K（span 归约顺序不同但等价；容差内，overlap 0.999775 不变）。
- 结果（`results/step_kernel_profile_b4p128_extend_dense_tile_*.json`）：

```text
extend forward: 133.9 → 130.2 ms
dense extend 块: 24.0 → 17.8 ms（q 9.9→6.3、o 9.5→7.0，kv 持平）
decode forward: 13.13 ms 不变
```

- gate：cudagraph 12/12、语义 5/5、minivllm prefix match、单测 31/31。

### 4.3 extend 图捕获 PoC：上限 1.41x（2026-08-31 追加）

`scripts/bench_extend_graph_poc.py`：常驻 48 层 CUTLASS 栈（引擎无关），
同一 512-token forward 分别 eager 计时与 CUDA graph 捕获重放计时
（`results/extend_graph_poc_b4p512_a800_20260831.json`）：

```text
eager p50:        131.8 ms（与引擎 extend forward 130.2ms 吻合——PoC 忠实）
graph replay p50:  93.6 ms   → 1.41x
replay == eager:  逐位一致（捕获合法，无隐藏 host 同步）
```

- **桶捕获 prefill 的可回收上限 ~38ms**（130→~94ms），是剩余 56ms
  间隙的大头但非全部：重放 93.6ms vs kernel 总时间 ~72ms，图内仍余
  ~21ms 的 kernel 间设备端间隙（每层几十个小 kernel 的调度）。
- 工程含义：engine 侧需要 prefill 分桶静态形状 + 输入缓冲复用
  （decode 图机制延伸）；按本 PoC，投入产出为 extend/TTFT 1.4x，
  值得做但是独立的大工程项。捕获逐位一致也说明当前 kernel 栈
  （含 split-K、tile 规则、校验缓存）完全 capture-safe。

### 4.4 moe grouped M64 带宽复查（2026-08-31 追加）

预填形 sweep（`results/moe_grouped_w4a16_m64_prefill_sweep_*.json`，
assignments > 2048 → M64 路径）：

| T | gate_up | bw% | down | bw% |
| --- | --- | --- | --- | --- |
| 512 | 291.8µs | 28.9 | 304.1µs | 27.6 |
| 1024 | 425.0µs | 23.5 | 446.5µs | 22.1 |
| 2048 | 670.7µs | 19.2 | 760.3µs | 17.0 |
| 4096 | 1236.0µs | 15.6 | 1408.0µs | 13.6 |

两个不同机制：

1. **T≥1024 的退化是行 tile 权重重读**：M_e≈T×8/128，每 expert
   ⌈M_e/64⌉ 个行 tile 各自重读同一条 128 列权重条带。T=4096 时
   4 个行 tile → 真实 DRAM 利用率 ≈ 4×15.6% ≈ 62%——kernel 在满负荷
   流送但做冗余功。修法是更大的 M tile（M128）或 L2 感知调度，属
   结构性工作。
2. **T=512（b4/p128 的实际场景，36.1ms 块）是真实 28.9%**（每
   expert 1 个行 tile、无重读）。占用假设被 A/B 证伪：
   `__launch_bounds__(128,3)` 把 M64 压到 168 寄存器（零溢出，纯
   重编排）并提到 3 CTA/SM，结果 **T=512 0.76x、T=2048 0.84x、
   decode 同降**（`results/moe_grouped_w4a16_m64_launchbounds3_*.json`，
   已回退并复测 292.9µs≈基线）。结论：重编排代价 > 占用收益；
   M64 的 28.9% 不是 launch_bounds 可修的占用问题。

**候选（排队，非本单元）**：M_e≈32 场景的 M32 tile（精确贴合 +
更低压寄存器预算，需 TiledMMA 设计与单测——一个完整单元）；大
M_e 的 M128 tile（消重读）。当前 prefill 侧维持 M64 现状。

### 4.5 vLLM A/B 环境搭建中止（2026-08-31）

> **2026-09-01 补记**：环境已在无卡窗口建成（深夜限速解除后
> wheels 3.7GB 下载 + 离线安装到网盘 venv），A/B 全套重跑完成，
> decode 侧达到持平至略优——见 `vs_vllm_ab.md` §9。

按 TODO §1.4 在数据盘（`/root/autodl-tmp`，50GB 空闲）新建
`venvs/qwen-vllm` 并安装 vllm==0.8.4 的尝试**已中止**：实例公网出口
实测封顶 ~1MB/s（8 路并行 range 聚合仍 1.0MB/s，判定为平台级限速
而非镜像/单连接问题），全量 ~10GB 需数小时，租卡时间不划算。临时
目录/缓存/半成品 venv 已清理，数据盘恢复空白。对照数据待带宽窗口
（或离线 wheel 拷贝）后一条命令补齐：`bench_vs_vllm.py` 默认路径即
为该 venv 布局。

## 5. 复现命令

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B scripts/profile_step_kernels.py \
  --profile-phase extend \
  --json-out docs/kernel_notes/results/step_kernel_profile_b4p128_extend.json \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4

env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B scripts/bench_extend_graph_poc.py \
  --json-out docs/kernel_notes/results/extend_graph_poc_b4p512.json \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4
```



按 TODO §1.4 在数据盘（`/root/autodl-tmp`，50GB 空闲）新建
`venvs/qwen-vllm` 并安装 vllm==0.8.4 的尝试**已中止**：实例公网出口
实测封顶 ~1MB/s（8 路并行 range 聚合仍 1.0MB/s，判定为平台级限速
而非镜像/单连接问题），全量 ~10GB 需数小时，租卡时间不划算。临时
目录/缓存/半成品 venv 已清理，数据盘恢复空白。对照数据待带宽窗口
（或离线 wheel 拷贝）后一条命令补齐：`bench_vs_vllm.py` 默认路径即
为该 venv 布局。

## 5. 复现命令

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B scripts/profile_step_kernels.py \
  --profile-phase extend \
  --json-out docs/kernel_notes/results/step_kernel_profile_b4p128_extend.json \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4

env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/bin/python -B scripts/bench_extend_graph_poc.py \
  --json-out docs/kernel_notes/results/extend_graph_poc_b4p512.json \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4
```

