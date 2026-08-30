# Unified Scheduler 收尾工作 Handoff

- 更新时间：2026-08-30
- 交接基线：`7a3a17baf4b1fce92ebf773ac4aaa273c91c6863`
- 目标模型：`/opt/models/Qwen3-30B-A3B-GPTQ-Int4`，当前只验证 TP=1
- 默认执行策略：`single_forward`
- 历史调度基线：`2f214426530e2841e7d24c73ee0dfa914d62df56`

本文面向下一位直接进入项目继续工作的 agent。它不是重构过程回顾，而是当前
事实、未完成事项、实验方法和停止条件的操作手册。

开始前先执行 `git status --short` 并重新确认 HEAD。本文创建时工作区是干净的；
如果接手时不是干净状态，已有修改均视为用户或其他会话所有，不得 reset、checkout、
批量 add 或覆盖。

## 1. 一句话结论

**strict unified scheduler 的主架构已经完成，不要再重写一遍。** 当前真正的遗留是：

1. 收紧 request 长度、KV block size、preemption/rollback、commit failure 和 no-fit
   等正确性边界。
2. 用真实 Qwen3-MoE 建立 `single_forward` 与 `split_graph_eager` 的 break-even
   数据，而不是用 graph replay token 数猜性能。
3. 将 pre-Lyyca `PrefillFirstScheduler` 与 unified scheduler 的 policy A/B 扩展为
   多重复、交替顺序的可复现实验。
4. 根据数据决定是否实现 `execution_policy="auto"`；没有稳定收益区时，保持现状
   就是正确结论。
5. 补齐状态机与 fault-injection 测试、更新最终结论，然后结束 scheduler 主线，
   回到 `TODO.md` 规定的 kernel 工作。

## 2. 最终目标和停止条件

最终目标不是“功能数量接近 vLLM”，也不是“所有 mixed step 都命中 CUDA Graph”。
完成态应同时满足：

- 默认 Scheduler 只使用 request-level `computed -> target -> scheduled` progress，
  waiting/running 只表达 admission/KV residency，不表达 prefill/decode 类型。
- KV 以 range reserve、成功 commit、失败 rollback 管理；未成功计算的 full block
  永远不可被 prefix lookup 命中。
- Scheduler 只输出统一 `SchedulerOutput`；execution shape 只能由 ModelRunner 从
  token range 派生，不能反向污染 Scheduler 状态机。
- chunked prompt、prefix hit、decode、preemption/resume、runner failure、EOS 和
  `max_tokens` 的关键不变量都有 deterministic CPU tests。
- scheduler-policy A/B 与 execution-policy A/B 各自使用正确 baseline、固定其他变量，
  并保存原始结构化结果。
- Qwen3-MoE 的默认 execution policy 有真实 A800 数据依据；默认值以吞吐和延迟为准，
  不以 graph 覆盖率为准。
- 文档清楚区分“当前实现”“历史审计”“条件性研究项”，不再让旧快照误导接手者。

达到以上条件后，应明确宣布 unified scheduler 重构收口。以下能力不阻塞收口：

- speculative decoding 的 accepted/rejected/partial-commit 协议；
- priority/fair scheduler；
- async scheduling、in-flight abort/preemption fence；
- partial-block prefix cache；
- runner-side 增量 request state cache；
- piecewise/full heterogeneous CUDA Graph；
- TP>1 Qwen3-MoE；
- CUTLASS decode attention + CUDA Graph。

这些只能在用户明确要求且有目标 workload 证据时单独启动，不要预先搭空框架。

## 3. 当前实现的冻结事实

### 3.1 已完成的提交链

| commit | 已完成内容 |
| --- | --- |
| `8cf44f9` | request progress、事务型 KV、统一 SchedulerOutput 和基础测试 |
| `255141f` | `SchedulerOutput -> ModelRunner.run() -> commit/rollback` 接入 engine |
| `f402401` | typed attention context 替换为统一 `AttentionMetadata` |
| `1481fc5` | benchmark、smoke 等工具迁移到统一接口 |
| `3d80bf8` | 删除默认路径中的 legacy typed scheduler/executor API |
| `bdbc0e5` | `BatchDescriptor -> ExecutionPlan` dispatcher 和逐 step 指标 |
| `355f5a1` | pre-Lyyca `PrefillFirstScheduler` baseline adapter 与 scheduler A/B |
| `60158de` | Qwen3-MoE pure-decode CUDA Graph replay |
| `7a3a17b` | opt-in heterogeneous `split_graph_eager`、correctness smoke 和 pilot |

当前默认 engine、server、benchmark 和 Qwen3-MoE 路径不再返回
`(prefill_seqs, decode_seqs)`，也不存在 `prepare_prefill/prepare_decode/prepare_mixed`
三套执行入口。benchmark-only 的 `PrefillFirstScheduler` 可以保留类型化局部变量，
因为它只复现历史 policy，不参与默认 engine，也不改变 strict unified 定性。

### 3.2 必须保持的核心不变量

```text
对每个 request r：

0 <= committed(r) == valid_kv_frontier(r) <= target(r) <= max_model_len
need(r) = target(r) - committed(r)

一次 schedule 只分配：
0 < scheduled(r) <= need(r)

forward 进行中：
reserved_frontier(r) = committed(r) + scheduled(r)

成功：reserve -> forward/logits/sample -> commit
失败：reserve -> forward/logits/sample failure -> rollback
```

需要特别保持的架构边界：

```text
Scheduler        统一 token progress 和 token/KV budgets
BlockManager     管理 range reservation、valid/publish 和 rollback
ModelRunner      从统一 range 派生 single/extend/heterogeneous shape
Attention        根据统一 metadata 选择 extend/single kernel group
Dispatcher       选择 eager、decode graph 或 opt-in split
```

mixed batching 是统一 progress 自然形成的一种 batch composition，**不是** strict
unified 的判定标准。

### 3.3 当前真实调用链

```text
LLMEngine.add_request()
  -> Sequence(status=WAITING, computed=0, target=len(prompt))
  -> Scheduler.add()

LLMEngine.execute_step()
  -> Scheduler.schedule()
     -> running-first: need = target - computed
     -> waiting admission: lookup_prefix -> attach_prefix -> 同一个 need 公式
     -> BlockManager.reserve_slots(start=computed, num_tokens=scheduled)
     -> SchedulerOutput(scheduled_requests, num_scheduled_tokens, step_id)
  -> ModelRunner.run(SchedulerOutput)
     -> build_unified_input_layout()
     -> BatchDescriptor.from_layout()
     -> build_execution_plan()
     -> eager / decode graph / opt-in split
     -> logits -> Sampler -> ModelRunnerOutput
  -> Scheduler.commit_step()
     -> KV commit/publish -> advance computed -> append sampled token -> finish/detach

exception
  -> Scheduler.rollback_step(step_id)
  -> 下一轮 Scheduler.schedule()
```

### 3.4 当前 execution dispatcher 矩阵

`single` 是由 `num_scheduled_tokens == 1` 派生的 execution shape，通常是 decode，
但它不是 Scheduler 中的 request 类型。

| 条件 | 当前行为 | reason | forward 数 |
| --- | --- | --- | ---: |
| `enforce_eager=True`，任意 shape | 整步 eager | `eager_enforced` | 1 |
| pure extend | eager | `eager_extend` | 1 |
| pure single，存在覆盖 batch 的 graph | replay 最小可覆盖 graph shape | `decode_graph` | 1 |
| pure single，无可用 graph | eager fallback | `eager_graph_unavailable` | 1 |
| heterogeneous，默认 `single_forward` | 整步单次 eager | `eager_extend` | 1 |
| heterogeneous，显式 `split_graph_eager` 且 graph 可用 | extend eager + single graph | `split_graph_eager` | 2 |
| heterogeneous，显式 split 但 graph 不可用 | 整步 eager fallback | `eager_graph_unavailable` | 1 |

CUDA Graph 捕获的是完整 `self.model(input_ids, positions)` 的 decode shape，不只是
attention。当前捕获 batch size 为 `1/2/4/8`，之后从 `16` 起按 `16` 递增；实际
single 数量使用不小于它的最小已捕获 shape。split 因而会多执行一次完整 48 层
Qwen3-MoE forward，包括 router、dispatch、grouped experts 和 combine。

当前 Qwen3-MoE graph 组合固定为 FlashAttention decode + Triton KV write；模型
其余已接入的 norm/RoPE/MoE/GPTQ 路径使用当前 CUTLASS 配置。`Config` 仍拒绝
CUTLASS decode attention 与 graph 同时开启。Qwen3-MoE runner 当前只支持 TP=1。

### 3.5 关键文件地图

| 文件 | 接手时重点阅读 |
| --- | --- |
| `nanovllm/engine/sequence.py` | `num_computed_tokens`、target、pending、sample 后 target 增长 |
| `nanovllm/engine/scheduler.py` | 单一 range loop、preemption、pending step、commit/rollback |
| `nanovllm/engine/block_manager.py` | prefix attach、reserve/commit/rollback、refcount/publish |
| `nanovllm/engine/scheduler_output.py` | Scheduler/Runner 跨层契约与 execution metrics |
| `nanovllm/engine/llm_engine.py` | 同步 step transaction |
| `nanovllm/engine/model_runner.py` | unified layout、descriptor、plan、split、graph capture/replay |
| `nanovllm/utils/context.py` | `AttentionMetadata` |
| `nanovllm/layers/attention.py` | extend/single 分组与 KV 读写 |
| `nanovllm/engine/prefill_first_scheduler.py` | benchmark-only 历史 baseline adapter |
| `bench.py` | 单 policy workload、逐 step/request metrics |
| `bench_mixed.py` | prefill-first vs unified 的 scheduler-policy A/B |
| `scripts/run_qwen3_moe_cudagraph_smoke.py` | pure-decode/split correctness，不是性能 benchmark |

### 3.6 设计文档的历史段落陷阱

`docs/unified_scheduler_design.md` 是演进文档，不是每一段都描述当前 HEAD：

- 开头“重构前结论”以及第 3 节 typed prefill/decode 审计针对旧快照
  `61aca4...`，其中“没有 computed frontier/reservation/split”等内容已经过时。
- 第 19.1 节“当前无 GPU”是当时状态，已被第 19.4–19.6 节 A800 实测取代。
- Phase 0–5 仍保留提案式措辞；当前进度以文档开头、第 19.4–19.6 节、Phase 5
  的“当前进度”、Phase 6“已完成”和当前源码为准。
- 没有名为 `RequestProgress`、`RequestKVState` 或 `InputBatchBuilder` 的类，不等于
  对应职责未实现；判断必须看数据和调用契约，不能按提案类名打勾。
- `spec_token_ids` 目前只是前向兼容字段，不能写成“已支持 speculative decoding”。

## 4. 已有证据，以及它们能证明什么

### 4.1 Scheduler policy A/B

原始结果：`docs/scheduler_ab_qwen3_moe_a800_20260828.json`。

该实验固定 eager，在相同当前模型、kernel、ModelRunner、文本 workload 和 TP=1
执行栈上比较：

- baseline：`PrefillFirstScheduler`，精确溯源 pre-Lyyca commit `2f214426...`；
- candidate：默认 unified `Scheduler`。

一次 A800 样本中，两侧均为 18 次 forward、120 个 eager single token、1841 个
eager extend token、一个 256-token prefix hit，且无 preemption/rollback。late request
到达时，baseline 单独执行 709 extend tokens；unified 同步执行相同 extend tokens 和
4 个 incumbent single tokens。unified 的 initial-cohort ITL p99 从 `0.6745 s` 降至
`0.4590 s`，output throughput 从 `27.6541` 变为 `27.4761 tok/s`。

它证明 unified 消除了该 trace 中 late prefill 整轮跳过 incumbent token 的最长间隔；
它不证明吞吐提升，也不评价 CUDA Graph。当前只有单机单次样本，仍需重复实验。

### 4.2 Pure-decode CUDA Graph correctness

原始结果：`docs/qwen3_moe_cudagraph_a800_20260829.json`。

`bs=1/2/4 × 2` 个真实 Qwen3-MoE eager/replay case 共 6/6 通过；完整 logits 和所有
层新 KV slot 的 max/mean absolute error 均为 0，graph 对象未 recapture，指标分别
报告 1/2/4 个 replay token 和一次 model forward。

它证明当前 Qwen3-MoE 可以真实 replay pure-single/decode graph；它不证明 split 有益，
也没有覆盖 padded graph batch（例如实际 bs=3 使用 graph bs=4）。

### 4.3 Heterogeneous split correctness 与性能 pilot

correctness 原始结果：`docs/qwen3_moe_split_graph_eager_a800_20260829.json`。

decode `bs=1/2/4 × 2`、extend tokens=3，共 6/6 通过；single-forward eager 与 split
的完整 logits、Top-1、所有层 decode KV 和 extend KV 均一致，误差为 0。split 正确
报告 2 次 model forward、1/2/4 个 graph single tokens 和 3 个 eager extend tokens。

online pilot 原始结果：

- `docs/qwen3_moe_execution_single_forward_a800_20260829.json`
- `docs/qwen3_moe_execution_split_graph_eager_a800_20260829.json`

两侧使用同一个 unified Scheduler，只切换 execution policy；step shape 和最终
completion token IDs 完全一致。结果为：

| 指标 | single forward | split graph/eager |
| --- | ---: | ---: |
| output tokens/s | 20.3421 | 18.3555 |
| model forwards | 12 | 16 |
| graph replay single tokens | 39 | 56 |
| eager single tokens | 17 | 0 |
| heterogeneous wall time | 1.2446 s | 1.7263 s |
| initial ITL p99 | 0.3350 s | 0.4543 s |
| late TTFT p99 | 0.9202 s | 1.2813 s |

四个 heterogeneous step 的 `(single requests, extend tokens)` 及 wall time 为：

```text
(2, 254): 0.3245 s -> 0.4450 s
(3, 253): 0.3326 s -> 0.4542 s
(5, 251): 0.3349 s -> 0.4521 s
(7,  10): 0.2525 s -> 0.3749 s
```

该 pilot 中 split 的 output throughput 约下降 9.8%，heterogeneous wall time 约增加
38.7%。但它是 single 后 split、单 seed、单次、无 workload warmup，不能外推为
所有 shape 都失败，也不能产生自动阈值。它足以支持当前决定：**默认继续使用
`single_forward`，split 仅为显式实验开关。**

## 5. Baseline 规则：不得违反

这里有两种完全不同的 A/B，必须分开：

| 问题 | 固定项 | A | B |
| --- | --- | --- | --- |
| Scheduler policy 是否改善在线调度 | 当前模型、kernel、ModelRunner，`enforce_eager=True` | pre-Lyyca `PrefillFirstScheduler` | unified `Scheduler` |
| heterogeneous execution 是否值得 split | 当前 unified Scheduler、模型、kernel，graph 开启 | `single_forward` | `split_graph_eager` |

调度 baseline 只能是 `2f214426530e2841e7d24c73ee0dfa914d62df56` 的
prefill-first/disjoint policy adapter。`54a369e` 引入的旧 mixed scheduler、迁移期
legacy mixed 路径以及任何 Lyyca-101 之后的 mix 实现都不得作为 baseline。

不要用 `bench_mixed.py` 测 execution-policy break-even；该文件的职责是 scheduler
policy A/B，默认强制 eager。也不要用 correctness smoke 的单次 wall time 宣称性能；
smoke 没有正式 warmup/repeat/percentile 设计。

## 6. 遗留工作与推荐顺序

### P0.1 先闭合正确性边界

这是下一位 agent 建议先完成的第一个小 milestone。先写失败/边界测试，再做最小
修复，不要借机重构已工作的统一主链。

#### A. 落实 `max_model_len`

设计不变量要求 `target <= max_model_len`，但当前 `Scheduler` 不保存该值，
`LLMEngine.add_request()` 也没有验证 `prompt_len + max_tokens`。超长请求可能直到
positions、attention 或 graph block-table copy 才失败。

验收：

- 在 GPU 执行前给出包含 request 长度与上限的明确错误。
- 覆盖 prompt 已超限、`prompt + max_tokens` 超限和恰好等于上限。
- server 与 offline 入口不能产生不同语义。

#### B. 统一 KV block size 权威

`Sequence.block_size` 和 `Sequence.block()` 固定按 256 切分，但 `Config` 当前允许
任意 256 的倍数，BlockManager/ModelRunner 又使用 config 值。配置 512 时可能在
commit full block 时触发 incomplete-block assertion。

对当前项目最小的两个合法选择是：

1. 明确当前只支持 256，并把 Config 校验收紧为 `kvcache_block_size == 256`；或
2. 删除 Sequence 对 block size 的独立权威，由 BlockManager 的配置统一切分。

没有 512 workload 需求时优先选择更小的显式约束，不要假装支持未验证布局。

#### C. 定义 preemption 与 rollback 的事务边界

`Scheduler._reserve_running_with_preemption()` 在 schedule 阶段会立即 detach victim、
把 computed 清零并移回 waiting；`rollback_step()` 只回滚 reservations 和新 admission，
不恢复本轮 preemption。runner 失败后，victim 的 partial progress 可能丢失。

先加 `preemption + runner failure` 测试，再明确选择并记录语义：

- 将 preemption 纳入完整 step transaction，并能够恢复；或
- 明确 preemption 是 schedule-time committed mutation，证明 failure 后只会安全
  recompute，不会错误命中/泄漏 block，并修正文档中“整步完全回滚”的表述。

不能在没有测试的情况下继续同时声称两种语义。

#### D. 定义 commit failure

当前 `commit_step()` 会逐个 publish reservation，然后更新 Sequence。若中途 CPU
bookkeeping 失败，Engine 会调用 rollback，但已经 commit 的 reservation 已从 pending
表移除，二次 rollback 可能再次失败。

用真实 `Scheduler`/`BlockManager` 做 fault injection，并选择一种明确契约：

- commit 前完成所有可失败校验，使 commit mutation 实际不可失败；
- 将 commit bookkeeping failure 定义为 fatal engine error，不声称可恢复；或
- 实现真正的两阶段 CPU commit。

不要仅依赖 `tests/test_llm_engine_unified_transaction.py` 的 fake scheduler；它只证明
wrapper 尝试 rollback，不证明真实 partial commit 可回滚。

#### E. 定义 no-fit 与 waiting HOL 行为

Scheduler 目前先按 token budget 选择 range，再尝试 KV reservation，不会将 range
缩小到当前 KV 能容纳的大小。一个过大的 chunk 可能触发 preempt/break 和
`RuntimeError`，waiting head 也会挡住后续更小请求。

需要选择并测试以下 policy：

- 缩小本轮 scheduled range 以适配 KV；
- 对永远无法放入总 KV capacity 的 request 立即给出诊断性拒绝；
- 若保留 FIFO head-of-line blocking，明确其上界和错误，不得无限重复同一失败。

完成标准不是复制 vLLM policy，而是当前行为有确定契约、不会死循环或静默饥饿。

### P0.2 建立 execution-policy break-even 曲线

正确性边界闭合后，先做 benchmark，**不要先实现 `auto`**。建议分两层测量。

#### 层 1：heterogeneous shape microbenchmark

建议新增一个专用 execution-policy benchmark；可复用
`run_qwen3_moe_cudagraph_smoke.py` 的 KV prime、SchedulerOutput 构造和 KV snapshot
恢复，但不要把 performance loop 塞进 correctness 判定。

固定一次模型加载，对同一个 heterogeneous input/KV state 比较 single 与 split：

```text
actual single request count D: 1, 2, 3, 4, 5, 8
total extend tokens E:          2, 8, 32, 128, 256
context length:                 128, 512；资源允许再加 2048
extend request layout:          先 1 个，再补少量 ragged multi-request case
input variants/seeds:           >= 3
timed repeats per cell:         >= 10
order:                          AB/BA 或 ABBA 交替
```

`D=3/5` 用于覆盖 graph padding 边界；若资源允许再增加 `D=9/16`。每个 cell 必须：

- 两侧使用同一输入、同一 KV snapshot、同一 model/kernel/backend；
- 各自 warmup，CUDA synchronize 包围计时；
- 比较完整 logits 和新增 KV，不能只测 wall time；
- 记录实际 graph batch size 和 padding，而不是只记录请求数。

结构化 JSON 至少包含：

```text
git_commit / git_dirty
device_name / torch_version / cuda_version
model / effective backends / dtype / TP
D / E / num_extend_requests / max_query_len / context lens
graph_batch_size / padded_slots
run_order / seed-or-input-variant / repeat
single and split raw latencies + avg/p50/p90
latency ratio
model_forward_count
graph_replay/eager single tokens
eager extend tokens
fallback reason
logits/KV correctness error
```

#### 层 2：真实在线 workload A/B

用 `bench.py` 在 fresh process 中固定：

```text
--scheduler-policy unified
省略 --enforce-eager（bench.py 当前没有 --no-enforce-eager 参数）
decode attention = flash
KV write = triton
其余 Qwen3-MoE backend、模型、文本 prompt、seed、到达 trace 均相同
```

成对交替运行 `single_forward` 与 `split_graph_eager`，至少多 seed、多重复并打开
warmup。用 initial request 数、late request 数/长度和 token budget 构造目标 shape；
必须从 JSON 的真实逐 step `single_request_count`、`extend_token_count` 验证 D/E，
不能假设 CLI 参数必然产生预期 batch。

主要比较：

- heterogeneous step wall time；
- output tokens/s；
- initial-cohort ITL p90/p99；
- late-cohort TTFT p90/p99；
- model forward count；
- graph/eager token placement 与 fallback；
- step shapes 和 completion token IDs 是否一致。

#### `auto` 的决策门

只有同时满足以下条件才进入自动策略实现：

- split 在连续的 shape 区域内稳定快于 single，优势显著大于重复方差；
- 边界在不同 input variant、AB/BA 顺序和邻近 shape 上可复现；
- workload-level 吞吐与 tail latency 没有不可接受回退；
- 决策所需特征能在 forward 前从 `BatchDescriptor`/layout 得到。

若 context length 或 graph padding 对边界有实质影响，可以最小扩展 descriptor；不要
读取上一步 wall time 做不可复现的在线自适应。自动选择必须留在 ModelRunner dispatcher，
不能让 Scheduler 为了 graph 拒绝本可执行的 prompt token。

如果没有稳定收益区：

- 保持 `single_forward` 默认；
- 保留 `split_graph_eager` 为 research-only opt-in，或在后续明确删除；
- 在报告中写明“未实现 auto，因为没有收益证据”。

这同样是完整且可接受的最终结果。

### P0.3 补齐 scheduler-policy A/B

现有 `bench_mixed.py` 每次固定先跑 baseline、再跑 unified，且归档只有单次样本。
应增加一个很薄的 repeat/order wrapper，或最小扩展现有工具，使其：

- 两侧始终 `enforce_eager=True`，隔离 CUDA Graph；
- 使用 fresh process，按 AB/BA 或 ABBA 交替顺序；
- 至少 3 个 seed、每个顺序至少 3 次；
- 保存每个 raw `bench.py` payload、命令、顺序、commit、dirty 状态和环境；
- 聚合 median/p90 与分布，不只输出单个 ratio。

至少覆盖四类真实文本 online workload：

1. decode 请求运行期间到达一批中等 prompt（当前主场景）；
2. late long prompt 需要多轮 chunk；
3. 共享一个完整 256-token prefix 的 late requests；
4. KV 紧张、会发生可控 preemption/resume 的场景。

每个 case 同时报告 initial ITL、late TTFT、output throughput、forward 数、scheduled
tokens、prefix hit、preemption 和 rollback。不要预设 unified 一定提高吞吐；它的主要
预期收益是减少 incumbent decode 的长间隔，同时可能增加或保持相同计算成本。

### P1 补齐随机状态机和边界矩阵

当前已有 long prompt chunk、一个 heterogeneous allocation、new-admission rollback、
preemption/resume、基础 KV reserve/commit/rollback、layout/dispatcher/split tests。
以下仍应补齐：

- token budget 精确耗尽与 `max_num_seqs` admission 上限；
- 多请求不同 chunk 长度；
- prefix 0% / full-block / 至少保留一个 logits-producing token；
- EOS 与 `max_tokens` finish 后无 block/reservation 泄漏；
- runner-output ID/sample validation failure 后真实 reservation 回滚；
- committed partial block 在 forward fault 后正确重算；
- prefix hash collision、duplicate full block、refcount 和 stale hash entry；
- padded graph batch（实际 3/5 请求）与更长 context 的 eager/replay 对齐；
- 随机 add/schedule/commit/rollback/preempt/finish 状态机，逐轮断言第 3.2 节不变量；
- running-first greedy policy 下长 prompt/fresh request 的 starvation 行为。

这部分优先建立 deterministic seed 和最小失败 trace；不要为了 property-test 框架
引入大型新依赖。

### P2 文档收口

完成 P0/P1 后更新 `docs/unified_scheduler_design.md`：

- 在开头增加“当前实现状态”索引，明确第 3 节是历史快照；
- 将 Phase 0–6 的实际完成状态与提交写清；
- 归档 execution-policy sweep 和 scheduler-policy A/B 的原始 JSON/汇总；
- 写出默认 execution policy 的证据与适用硬件/shape；
- 将未选择的 Phase 7 能力标为 deferred，而不是悬空 TODO；
- 记录已知限制：TP=1、block size、CUTLASS decode graph 等。

收口后回到 `TODO.md` 的 kernel 主线，不继续横向扩展 Scheduler。

## 7. 接手后的推荐执行顺序

1. **只读复核**：status、HEAD、`.agents/platform.md`、本文、设计文档当前进度段、
   上述核心源码和已有 tests。
2. **跑窄 CPU 基线**：确认接手点没有回归。
3. **P0.1 正确性 hardening**：先失败测试，再最小修复；建议拆成独立小提交。
4. **实现 shape benchmark**：只增加 benchmark/schema/tests，不增加 auto。
5. **跑 Qwen3-MoE correctness + shape sweep**：原始 JSON 不丢弃。
6. **跑 workload-level execution A/B**：fresh process、交替顺序、多重复。
7. **过 decision gate**：有稳定收益才实现 auto；否则冻结 single default。
8. **扩展 scheduler-policy A/B**：必须使用 pre-Lyyca baseline 且固定 eager。
9. **P1 状态机/边界测试**：根据前述实验暴露的真实问题排序。
10. **更新设计和最终报告**：宣布 scheduler 线收口。

不要一次把 P0.1、benchmark、auto 和文档改动混成一个巨大提交。每个阶段先展示
拟提交文件和 commit message，获得用户明确批准后再提交；不得添加
`Co-Authored-By` trailer。

## 8. 现有验证命令

所有 Python 命令执行前必须完整读取 `.agents/platform.md`，使用其中记录的解释器。
本文创建时为 `/root/miniconda3/bin/python`，但接手时仍需重新读取，不得凭记忆使用。

### 8.1 CPU 单测

```bash
/root/miniconda3/bin/python -m unittest \
  tests.test_sequence_progress \
  tests.test_scheduler_output \
  tests.test_block_manager_transactions \
  tests.test_unified_scheduler \
  tests.test_llm_engine_unified_transaction \
  tests.test_prefill_first_scheduler \
  tests.test_model_runner_unified_layout \
  tests.test_benchmark_scheduler_ab \
  tests.test_qwen3_moe_cudagraph_smoke \
  tests.test_model_registry
```

CLI 变更后至少运行：

```bash
/root/miniconda3/bin/python bench.py --help
/root/miniconda3/bin/python bench_mixed.py --help
```

### 8.2 Qwen3-MoE pure-decode CUDA Graph correctness

```bash
/root/miniconda3/bin/python scripts/run_qwen3_moe_cudagraph_smoke.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --batch-sizes 1 2 4 \
  --max-model-len 64 \
  --gpu-memory-utilization 0.5 \
  --summary-json docs/qwen3_moe_cudagraph_a800_20260829.json
```

### 8.3 Qwen3-MoE heterogeneous split correctness

```bash
/root/miniconda3/bin/python scripts/run_qwen3_moe_cudagraph_smoke.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --batch-sizes 1 2 4 \
  --split-extend-tokens 3 \
  --max-model-len 64 \
  --gpu-memory-utilization 0.5 \
  --summary-json docs/qwen3_moe_split_graph_eager_a800_20260829.json
```

### 8.4 Scheduler policy A/B

```bash
/root/miniconda3/bin/python bench_mixed.py \
  --model /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --num-seqs 8 \
  --min-input-len 128 \
  --max-input-len 384 \
  --output-len 16 \
  --initial-num-seqs 4 \
  --late-arrival-step 2 \
  --max-model-len 1024 \
  --max-num-batched-tokens 2048 \
  --engine-max-num-seqs 8 \
  --gpu-memory-utilization 0.5 \
  --decode-attention-backend cutlass \
  --kv-cache-write-backend cutlass \
  --rms-norm-backend cutlass \
  --qk-norm-rope-backend cutlass \
  --quant-gemm-backend cutlass \
  --enforce-eager \
  --warmup \
  --json-out docs/scheduler_ab_qwen3_moe_a800_20260828.json
```

该命令用于复现已有单次归档；下一步正式实验必须由 repeat/order wrapper 输出新的
文件，不要覆盖已有 JSON。

### 8.5 当前 execution-policy online pilot

```bash
for policy in single_forward split_graph_eager; do
  /root/miniconda3/bin/python bench.py \
    --model /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
    --scheduler-policy unified \
    --execution-policy "$policy" \
    --num-seqs 8 --input-len 128 --output-len 8 \
    --initial-num-seqs 4 --late-arrival-step 2 \
    --max-model-len 256 --max-num-batched-tokens 256 \
    --engine-max-num-seqs 8 --gpu-memory-utilization 0.5 \
    --prompt-source text --decode-attention-backend flash \
    --kv-cache-write-backend triton --rms-norm-backend cutlass \
    --qk-norm-rope-backend cutlass --quant-gemm-backend cutlass \
    --no-warmup \
    --json-out "docs/qwen3_moe_execution_${policy}_a800_20260829.json"
done
```

这只是已有 pilot 的复现方式，不是最终 benchmark 方法。正式 A/B 必须替换为 warmup、
交替顺序、多重复、多 input variant 的驱动器，并写入新文件。

GPU 可用性会随请求变化。运行任何 GPU 测试前先检查设备；如果设备不可用，只能报告
静态/CPU 检查，不得声称跑过 CUDA Graph 或性能 benchmark。不得自动下载模型或依赖。

## 9. 最终验收清单

- [ ] 当前 HEAD 和工作区状态记录在最终报告中。
- [ ] 默认路径仍只有统一 `SchedulerOutput`，没有恢复 typed Scheduler contract。
- [ ] `target <= max_model_len` 在执行前被验证。
- [ ] KV block size 只有一个权威来源，配置与实现一致。
- [ ] preemption + runner failure 的事务语义被测试和文档化。
- [ ] real commit fault injection 已完成，commit failure 契约明确。
- [ ] no-fit/HOL 行为有 deterministic golden tests。
- [ ] CPU scheduler/KV/layout/transaction 测试全部通过。
- [ ] pure-decode graph 与 heterogeneous split correctness 在目标 Qwen3-MoE 上通过。
- [ ] execution-policy shape sweep 使用交替顺序、多 input variant、多重复并归档 raw JSON。
- [ ] workload-level single/split A/B 使用 unified scheduler，step shape 与 token IDs 一致。
- [ ] scheduler-policy A/B 使用 `2f214426` baseline、固定 eager、交替顺序和多重复。
- [ ] 默认 execution policy 的结论依据 latency/throughput，而不是 graph token 数。
- [ ] 若实现 auto，其逻辑仅在 ModelRunner dispatcher，且有 fallback reason/tests。
- [ ] 若不实现 auto，报告明确说明没有稳定收益证据，默认保持 `single_forward`。
- [ ] 设计文档的历史快照与当前状态已清晰分区。
- [ ] Phase 7 未选能力没有被伪装成当前支持，也没有阻塞收口。

## 10. 最容易犯的错误

1. 把 `docs/unified_scheduler_design.md` 第 3 节的旧审计当作当前源码。
2. 因为支持 mixed batching 就宣布 Scheduler unified，或因为 execution 层有
   single/extend 分类就宣布它不 unified。
3. 用 retired mixed scheduler 作为 baseline；正确 baseline 只能是 `2f214426`。
4. 把 scheduler-policy A/B 和 execution-policy A/B 混在一组实验中。
5. 用 graph replay token 增加推断性能提升；MoE split 会额外遍历完整 48 层。
6. 在没有 break-even 数据前把 split 或 auto 设成默认。
7. 把 `run_qwen3_moe_cudagraph_smoke.py` 的 correctness wall time 当正式 benchmark。
8. 为了 graph 命中让 Scheduler 拒绝本可执行的 extend token，破坏层次边界。
9. 因 `spec_token_ids` 字段存在就声称 speculative decoding 已实现。
10. 在 Qwen3-MoE TP=1 结果上外推 TP>1 collective correctness。
11. 用 CUTLASS decode attention 跑 graph；当前 Config 会明确拒绝该组合。
12. GPU 不可用时把静态检查写成实测结果，或覆盖已有原始 JSON。
13. 静默提交代码；提交前必须展示文件和 commit message 并取得用户批准。

完成 handoff 中的 P0/P1 后，如果数据没有提出新的 scheduler correctness 问题，下一位
agent 应结束这条重构主线，而不是继续添加 vLLM V1 的非目标功能。
