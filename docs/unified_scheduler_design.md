# Unified Scheduler 重构设计方案

## 重构前结论

在本文固定的重构前快照中，Scheduler **不能严格称为 unified scheduler**。它支持 decode-first mixed batching，但核心仍以 `prefill_seqs` / `decode_seqs` 两类请求进行调度、KV 分配、执行准备和返回，因此属于“部分统一/具有 unified 特征，但核心仍是 prefill/decode 类型化 scheduler”。最直接的证据是 [`Scheduler.schedule()`](../nanovllm/engine/scheduler.py#L39-L97) 返回 `tuple[list[Sequence], list[Sequence]]`，而 [`ModelRunner._prepare_run()`](../nanovllm/engine/model_runner.py#L368-L386) 再按三种类型组合选择 `prepare_prefill`、`prepare_decode` 或 `prepare_mixed`。

截至 2026-08-29，默认 engine、server、benchmark 和 Qwen3-MoE 诊断调用链使用唯一的 `SchedulerOutput -> ModelRunner.run() -> commit/rollback` 事务；benchmark 的执行形态只从 `num_scheduled_tokens` 派生为 `extend/single/heterogeneous`。Phase 6 legacy 清理已经完成：`Scheduler.schedule()` 只返回 `SchedulerOutput`，typed `postprocess/prepare_prefill/prepare_decode/prepare_mixed`、旧 KV allocate/append adapter 及 `Sequence.num_cached_tokens` 均已删除。Phase 5 已加入 `BatchDescriptor -> ExecutionPlan` dispatcher、逐 step execution metrics 和 opt-in `split_graph_eager`：Qwen3-MoE 的 FlashAttention decode + Triton KV write 路径支持 pure-decode graph replay，也能把 heterogeneous step 派生为 extend eager 与 decode graph 两个 forward；`enforce_eager=True` 仍无条件 eager，默认 `single_forward` 仍保持 heterogeneous 单次 eager，因为首次 A800 pilot 中 split 增加完整 MoE forward 后性能回退。benchmark-only 的 `PrefillFirstScheduler` 已按 `2f214426` 移植 prefill-first/disjoint policy，`bench_mixed.py` 现可在同一当前执行栈上做 `prefill_first` 与 `unified` 双进程 A/B；它不是默认 scheduler，也不是已废弃 mixed scheduler 的别名。

重构后的核心不变量是：

```text
对每个 request r：

0 <= committed(r) == valid_kv_frontier(r) <= target(r) <= max_model_len
need(r) = target(r) - committed(r)

一次 schedule 只分配：
0 < scheduled(r) <= need(r)

forward 进行中：
committed(r) == valid_kv_frontier(r) <= reserved_frontier(r)
reserved_frontier(r) = committed(r) + scheduled(r)

成功 commit 后：
committed(r) = valid_kv_frontier(r) = old_committed(r) + scheduled(r)
失败 rollback 后：
committed(r)、valid_kv_frontier(r) 保持不变
```

这里的 `target(r)` 是当前已知并需要计算的 token frontier，即 prompt、已采样 output 以及未来可能存在的 speculative token 的总长度。Scheduler 不再持有“这是 prefill request / 这是 decode request”的核心类型；prefill、decode、recompute、spec verification 都只是 `[committed, target)` 这个区间在不同阶段呈现出的 workload shape。

> 研究与源码快照：mini-vLLM `61aca4acb683f505b449ba55c1ef8648c0932cab`；vLLM `main` 的 `9c8e90eb2637a863ca14e47fd436b10ed7ba6536`（2026-08-25）。本文中的“当前”均指这两个快照。vLLM 的上游事实使用固定 commit 链接；本仓库事实使用仓库内源码链接；尚未存在的行为一律标为“提案”。

---

## 1. 判定标准与 vLLM V1 研究基线

### 1.1 本文采用的 strict unified scheduler 标准

一个 Scheduler 只有同时满足以下条件，才称为严格 unified：

1. 请求级核心状态使用统一 progress abstraction，至少能表达 `num_computed_tokens`、当前 target frontier 和本轮 `num_scheduled_tokens`。
2. prompt、output、prefix hit、chunked prefill、preemption 后的 recompute、speculative tokens 都通过同一个 `target - computed` 公式进入 token budget。
3. waiting/running 表示 admission/KV residency/可运行性，而不是 prefill/decode 类型。
4. KV 管理器接受“从某个 frontier 起为 N 个 token 预留 slot”的 range API，而不是 `allocate(prompt)` 与 `may_append(decode)` 两套 API。
5. Scheduler 输出是 request-level token allocation，例如 `{request_id: num_scheduled_tokens}`，而不是 `(prefill_seqs, decode_seqs)`。
6. 执行层可以根据 shape 选择不同 kernel 或 CUDA Graph，但这种分类由统一 metadata 派生，不能反向成为 Scheduler 的请求类型。

因此，“支持 mixed batching”“有 token budget”“一轮同时出现 prompt token 和 output token”都只是必要特征的一部分，不足以推出 unified。

### 1.2 vLLM V1 的上游事实

vLLM 官方 V1 guide 明确把 unified scheduler 描述为：prompt 和 output token 被同等对待，由类似 `{request_id: num_tokens}` 的字典分配固定 token budget，并由此统一支持 chunked prefill、prefix caching 和 speculative decoding（[V1 guide](https://docs.vllm.ai/en/stable/usage/v1_guide/)）。固定源码快照中的 [`Scheduler.schedule()`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/core/sched/scheduler.py#L468-L479) 也明确写道：没有独立 decoding/prefill phase；每个 request 只让 `num_computed_tokens` 追赶 `num_tokens_with_spec`。

对应的上游数据关系是：

- [`Request`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/request.py#L54-L185) 持有 `num_computed_tokens` 与 `spec_token_ids`；[`num_tokens_with_spec`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/request.py#L268-L272) 是已知普通 token 与 spec token 的总 target。
- running 请求的统一增量是 `num_tokens_with_spec + output_placeholders - num_computed_tokens`，再受模型长度和 budgets 截断（[`scheduler.py:541-558`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/core/sched/scheduler.py#L541-L558)）。
- prefix lookup 为 waiting request 推进局部 computed frontier，随后仍使用同一个差值计算 `num_new_tokens`（[`scheduler.py:769-881`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/core/sched/scheduler.py#L769-L881)）。
- [`SchedulerOutput`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/core/sched/output.py#L195-L230) 的核心字段是 `num_scheduled_tokens: dict[str, int]`，同时携带 new/cached request 增量、spec、encoder、KV connector 等辅助数据。
- [`KVCacheManager.allocate_slots()`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/core/kv_cache_manager.py#L314-L378) 接受 `num_new_tokens`、new/external computed tokens 和 lookahead tokens，接口本身是 range-oriented，而不是 prefill/decode-oriented。

上游的 waiting/running 也不是 prefill/decode 队列：`schedule()` 先遍历已经 admission 的 running requests，再在 running capacity 允许时从 waiting admission 新请求（[`scheduler.py:510-672`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/core/sched/scheduler.py#L510-L672)、[`scheduler.py:769-983`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/core/sched/scheduler.py#L769-L983)）。`max_num_seqs` 在初始化时映射为 maximum running requests，而 `max_num_batched_tokens` 映射为 maximum scheduled tokens（[`scheduler.py:112-119`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/core/sched/scheduler.py#L112-L119)）。preemption 会释放 request blocks、把 `num_computed_tokens` 重置为 0、清空 spec tokens，并 prepend 回 waiting（[`scheduler.py:1255-1293`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/core/sched/scheduler.py#L1255-L1293)）；resume 再通过统一 prefix lookup 恢复可复用 frontier。

需要避免一个误读：vLLM V1 的 Scheduler 统一，不表示执行层不再识别 workload shape。当前 V2 GPU runner 会由 `num_scheduled_tokens` 与 `num_computed_tokens` 派生 query 长度和 prefilling 标志（[`gather_batch_req_state`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/worker/gpu/model_runner.py#L990-L1036)），再构造 `query_start_loc`、positions 与 sequence lengths（[`prepare_inputs`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/worker/gpu/model_runner.py#L1037-L1141)）。这是 execution-derived shape classification，不是 Scheduler 的两套状态机。

此外，上游 `main` 的 `_update_after_schedule()` 会在 schedule 返回前乐观推进 `num_computed_tokens`，之后对 spec rejection 或外部 KV load failure 做修正（[`scheduler.py:1294-1320`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/core/sched/scheduler.py#L1294-L1320)）。本文提案**不照搬这一时序**：mini-vLLM 当前是同步单步执行，更适合采用显式 reserve → forward → commit/rollback，令 `num_computed_tokens` 始终表示已确认成功的 frontier。

### 1.3 性能比较基线

调度器性能比较固定使用仓库提交
`2f214426530e2841e7d24c73ee0dfa914d62df56`：它是 main 第一父链上首个
Lyyca-101 提交 `7405bc785f89d1983e172f0e73ae40c08f82f1cc` 的直接父提交。
该版本是 prefill-first、prefill/decode 分轮执行的 disjoint scheduler。提交
`54a369ea1132ec8dd244da5f086d3d78d9e1143e` 引入的 mixed scheduler 以及迁移期
保留的 legacy mixed 路径都不作为 baseline。

由于历史树没有当前 Qwen3-MoE 执行栈，MoE 对比应在固定当前模型、kernel、
ModelRunner 和硬件后，精确移植 `2f214426` 的调度 policy 作为 baseline adapter；
不能用整个旧树与当前栈直接比较，也不能把旧 mixed scheduler 的结果称为 baseline。

调度器 policy A/B 与 CUDA Graph A/B 是两项独立实验。2026-08-28 的调度器
A/B 显式固定 `enforce_eager=True`，因此该组数据不能评价 graph replay 或
graph/eager split。2026-08-29 起，Qwen3-MoE 可在 FlashAttention decode + Triton
KV write 下显式使用 pure-decode CUDA Graph；CUTLASS decode attention 与 graph
组合仍由 `Config` 拒绝。调度器 A/B 仍应在两侧固定同一个 execution policy，
对比 pre-Lyyca baseline adapter 与 unified scheduler 的 TTFT、ITL/TPOT、吞吐、
scheduled tokens、forward 次数、prefix hit 和 preemption。没有 dense 模型不是
调度器 A/B 或 pure-decode graph correctness 的阻塞条件。

当前实现使用见名知义的 [`PrefillFirstScheduler`](../nanovllm/engine/prefill_first_scheduler.py)，而不是按作者或提交命名。类内 `historical_source_commit` 固定溯源提交，但它只复现该提交的 prefill-first、整段 prompt、prefill/decode 分轮调度决策；KV reservation、`SchedulerOutput` 和 ModelRunner 均复用当前实现。这样比较变量是 scheduler policy，而不是旧执行栈与当前执行栈的整体差异。该类只由 benchmark policy `prefill_first` 选择，默认 engine 仍实例化 `Scheduler`。

[`bench.py`](../bench.py) 支持固定文本 token workload、按 scheduler step 注入 late requests、逐 token timestamp、initial/late cohort ITL/TTFT，以及 forward、graph/eager token、prefix hit、preemption、rollback 指标。[`bench_mixed.py`](../bench_mixed.py) 在两个独立进程中用完全相同的参数分别运行 `prefill_first` 与 `unified`，避免复用模型或 scheduler 状态。

## 2. 重构目标与非目标

### 2.1 目标（提案）

1. 用一个 request-level progress model 覆盖 prompt、chunked prompt、prefix hit、decode 和 recompute。
2. 用一个 schedule 主循环和一个 token budget 分配公式生成 mixed batch。
3. 将 KV 的“已有效”“已预留”“可跨请求复用”明确分离，并提供失败回滚。
4. Scheduler 与 ModelRunner 之间只传统一 `SchedulerOutput`，不传类型化 sequence lists。
5. ModelRunner 从 token ranges 构造通用 ragged metadata；Attention 可以派生 extend/decode kernel groups。
6. 保留 decode-only CUDA Graph 能力，并给 heterogeneous batch 一条可演进路线。
7. 迁移期间保持 offline generate、streaming server、TP shared-memory 调用和现有模型接口可验证。

### 2.2 非目标（提案）

1. 第一阶段不实现 speculative decoding；只保证数据模型不堵死未来接入。
2. 不在本次 Scheduler 重构中引入多模态 encoder budget、KV connector、remote KV 或 async scheduling。
3. 不照搬 vLLM 的所有队列、事件、priority policy 和混合 Mamba KV 逻辑。
4. 不要求第一版支持 heterogeneous full CUDA Graph；正确性优先于 graph 覆盖率。
5. 不改变采样算法的概率语义，也不扩展 sampling API。

## 3. 当前仓库的真实调用链与问题审计

### 3.1 当前调用链

```mermaid
sequenceDiagram
    participant E as LLMEngine / serve generation_loop
    participant S as Scheduler
    participant B as BlockManager
    participant R as ModelRunner
    participant A as model / Attention
    participant P as Sampler

    E->>S: add(Sequence) -> waiting
    E->>S: schedule()
    S->>B: decode: can_append/may_append
    S->>B: prefill: can_allocate/allocate
    S-->>E: (prefill_seqs, decode_seqs)
    E->>R: run(prefill_seqs, decode_seqs)
    R->>R: prepare_prefill/decode/mixed
    R->>A: 一次 model(input_ids, positions)
    A->>A: mixed 时每层拆 attention operator
    R->>P: sample(logits, temperatures)
    P-->>E: 每个 scheduled Sequence 一个 token
    E->>S: postprocess(all_seqs, token_ids)
    S->>B: finished 时 deallocate
```

离线入口在 [`LLMEngine.step()`](../nanovllm/engine/llm_engine.py#L54-L61)，服务入口在 [`NanoVLLMServer.generation_loop()`](../serve.py#L551-L575)。两者都直接解包 `(prefill_seqs, decode_seqs)`，调用 `ModelRunner.run()`，再调用 `Scheduler.postprocess()`。

### 3.2 请求与队列仍是隐式类型化的

[`Sequence`](../nanovllm/engine/sequence.py#L21-L37) 只有 `WAITING/RUNNING/FINISHED`、token 数、`num_cached_tokens` 与 block table，没有 computed frontier。新请求进入 waiting；整段 prompt 被一次性 allocate 后进入 running（[`scheduler.py:65-76`](../nanovllm/engine/scheduler.py#L65-L76)）。因而当前语义实际是：

- waiting：新 prompt，或被抢占后必须重新走完整 `allocate()` 的请求；
- running：已经完成过 prompt、下一轮固定走单 token decode 的请求；
- preemption：`RUNNING → WAITING`，释放全部 active blocks，并清零 `num_cached_tokens`（[`Scheduler.preempt`](../nanovllm/engine/scheduler.py#L99-L102)、[`BlockManager.deallocate`](../nanovllm/engine/block_manager.py#L105-L112)）。

队列名字本身不是问题；问题是它们与两套计算路径绑定。重构后 waiting/running 应只表达是否已 admission/持有 active KV，running 中允许存在尚未完成 prompt 的 chunked request。

### 3.3 `num_cached_tokens` 不是 computed frontier

`num_cached_tokens` 只在 `BlockManager.allocate()` 命中完整 prefix block 时增加（[`block_manager.py:84-103`](../nanovllm/engine/block_manager.py#L84-L103)）。一个没有 prefix hit 的 1000-token prompt 成功 forward 后，该字段仍为 0；释放后它又被无条件清零。因此它既不表示“已计算 1000”，也无法表达 chunked frontier 256、512、768。

该字段必须删除或降级为一次 admission 的 lookup result，不能直接重命名为 `num_computed_tokens`。

### 3.4 schedule 存在两套预算与 KV API

decode loop 对每个 running request 固定计 1 token，并调用 `can_append/may_append`（[`scheduler.py:45-61`](../nanovllm/engine/scheduler.py#L45-L61)）；prefill loop 对 waiting request 固定尝试整个 `len(seq)`，并调用 `can_allocate/allocate`（[`scheduler.py:65-76`](../nanovllm/engine/scheduler.py#L65-L76)）。这导致：

- 当前没有实现 chunked prefill。
- 长 prompt 不能由 `computed → target` 差值自然推进。
- mixed batch 剩余 token budget 放不下 waiting head 的整个 prompt 时直接 `break`，形成 head-of-line blocking。
- budget 检查先用完整 `len(seq)`，prefix lookup 却在 `allocate()` 之后才得到 hit，故高命中请求仍可能被错误挡在 budget 外。
- `can_allocate()` 要求 free blocks 足以容纳请求的全部 blocks，甚至不扣除潜在 cache hit（[`block_manager.py:65-66`](../nanovllm/engine/block_manager.py#L65-L66)）。
- `max_num_seqs` 是本轮局部计数，而不是被清晰定义的 admission/KV-resident 上限。

### 3.5 当前 prefix cache 的发布时机不安全

`BlockManager.allocate()` 在 model forward 前就为完整 token block 写入 hash/token IDs 并更新 `hash_to_block_id`（[`block_manager.py:84-103`](../nanovllm/engine/block_manager.py#L84-L103)）。同步主循环通常使另一个 request 不会在同一 forward 前复用这些 blocks，但 forward 异常后没有 rollback，hash 表仍可能指向没有有效 K/V 的 block。当前没有实现“reserved 但不可命中”与“forward 成功后 publish”的区分。

### 3.6 execution metadata 仍是三条路径

- pure prefill：[`prepare_prefill()`](../nanovllm/engine/model_runner.py#L223-L259) 取 `[num_cached_tokens, len(seq))`，构造 prefill `cu_seqlens_q/k`。
- pure decode：[`prepare_decode()`](../nanovllm/engine/model_runner.py#L261-L277) 每请求只取 `last_token`，构造 `context_lens/block_tables`。
- mixed：[`prepare_mixed()`](../nanovllm/engine/model_runner.py#L279-L332) 强制 prefill tokens 在前、decode tokens 在后，并用 `num_prefill_tokens` 作为连续切分点。

mixed batch 是**一次完整 model forward**，不是两个 model sub-batch：[`run_model()`](../nanovllm/engine/model_runner.py#L341-L366) 只调用一次 `self.model(input_ids, positions)`。但每个 [`Attention.forward()`](../nanovllm/layers/attention.py#L206-L239) 会在层内把前 `P` 个 token 走 varlen prefill attention、后半走 paged decode attention，再 `torch.cat`。这个事实说明 execution kernel 分类可以存在，但不应要求 Scheduler 返回类型化列表。

### 3.7 当前 CUDA Graph 的准确边界

[`capture_cudagraph()`](../nanovllm/engine/model_runner.py#L429-L464) 只捕获单 token/request 的 decode shapes：`input_ids/positions/slot_mapping/context_lens` 均为 `[bs]`，block table 为 `[bs, max_num_blocks]`。[`run_model()`](../nanovllm/engine/model_runner.py#L341-L366) 在 `is_prefill`、`enforce_eager`、总 token 数大于 512，或 `context.num_prefill_tokens > 0` 时走 eager。

所以 mixed scheduling **不会让 CUDA Graph 全局完全失效**：纯 decode 轮仍可 replay；但只要本轮混入任意 prefill token，该轮所有同行 decode token 都随整个 model forward 走 eager。当前没有 execution-layer forward split、graph-aware scheduling 或 piecewise graph。

### 3.8 当前没有实现的机制

- 当前没有实现 request-level `num_computed_tokens` / `num_scheduled_tokens`。
- 当前没有实现 chunked prefill。
- 当前没有实现 speculative decoding。
- 当前没有实现 KV reservation、commit、rollback 或 valid-state 标记。
- 当前没有实现 execution-layer mixed forward split。
- 当前没有实现 graph-aware scheduling、piecewise CUDA Graph 或 heterogeneous full graph。
- 当前测试中的 scheduler smoke 主要验证 workload 辅助函数，并不覆盖 Scheduler/KV 状态机（[`test_qwen3_moe_scheduler_smoke.py`](../tests/test_qwen3_moe_scheduler_smoke.py#L24-L62)）。

### 3.9 最小关键代码证据

当前 Scheduler 的类型化契约直接写在函数签名和两个 loop 中（[`scheduler.py:39-76`](../nanovllm/engine/scheduler.py#L39-L76)）：

```python
def schedule(self) -> tuple[list[Sequence], list[Sequence]]:
    prefill_seqs = []
    decode_seqs = []
    ...
    while self.running:                 # decode loop
        ...
        self.block_manager.may_append(seq)
        decode_seqs.append(seq)
    ...
    while self.waiting:                 # prefill loop
        ...
        self.block_manager.allocate(seq)
        prefill_seqs.append(seq)
```

执行层再次按类型选择 preparation path（[`model_runner.py:368-386`](../nanovllm/engine/model_runner.py#L368-L386)）：

```python
if num_prefill_seqs > 0 and decode_seqs:
    input_ids, positions = self.prepare_mixed(...)
elif num_prefill_seqs > 0:
    input_ids, positions = self.prepare_prefill(...)
else:
    input_ids, positions = self.prepare_decode(...)
```

mixed 时没有拆 model forward，但 Attention operator 明确按连续切分点拆开（[`attention.py:225-236`](../nanovllm/layers/attention.py#L225-L236)）：

```python
P = context.num_prefill_tokens
q_p, k_p, v_p = q[:P], k[:P], v[:P]
o_p = flash_attn_varlen_func(...)
o_d = self.decode(q[P:], k_cache, v_cache, context)
o = torch.cat([o_p, o_d])
```

而 graph gate 将任何带 `P` 的 batch 整体送入 eager（[`model_runner.py:341-353`](../nanovllm/engine/model_runner.py#L341-L353)）：

```python
if (... or context.num_prefill_tokens > 0):
    hidden_states = self.model(input_ids, positions)
```

## 4. 目标架构

### 4.1 分层原则（提案）

```text
LLMEngine / server
    │ add_request / step
    ▼
Scheduler
    │ 只理解 request progress、policy、budgets
    │ reserve_slots(start, count)
    ▼
KVBlockManager
    │ 管理 active valid / reserved / reusable cached blocks
    │ 返回 KVReservation
    ▼
SchedulerOutput
    │ {request_id: num_scheduled_tokens} + request snapshots
    ▼
ModelRunner
    │ 从 ranges 构造通用 ragged InputBatch
    │ 选择 eager / decode graph / split / piecewise
    ▼
model + Attention
    │ 从 query lengths 派生 extend/decode kernel groups
    ▼
Sampler / ModelRunnerOutput
    │ sampled tokens + per-request success
    ▼
Scheduler.commit_step() 或 rollback_step()
```

Scheduler 不知道 `prepare_prefill()` 或 decode graph；KV manager 不知道采样；Attention 不知道 waiting/running。每层只消费下一层稳定的数据契约。

### 4.2 建议保留与删除的抽象（提案）

保留：

- `SequenceStatus` 的 WAITING/RUNNING/FINISHED 基本生命周期；增加 PREEMPTED 仅用于可观测性，队列上仍归 waiting。
- `Sequence` 的 prompt/output token 容器与 sampling params。
- block table、full-block hash、refcount、free pool 这些基本概念。

删除或替换：

- 删除 `Sequence.num_cached_tokens` 作为长期状态；prefix hit 变成一次 lookup/attach 操作并推进 committed frontier。
- 删除 `Sequence.num_cached_blocks`；由 KV request state 的 valid/reserved frontier 推导。
- 删除 `Scheduler.mixed_batch` 作为“是否使用两类调度”的开关；如需性能策略，使用独立 execution policy。
- 删除 `can_allocate/allocate` 与 `can_append/may_append` 两套入口，替换为 `reserve_slots(request, start, count)`。
- 删除 `schedule() -> (prefill_seqs, decode_seqs)`，替换为 `SchedulerOutput`。
- 最终删除 `prepare_prefill/prepare_decode/prepare_mixed` 三分法及 `Context.is_prefill/num_prefill_tokens` 的连续布局假设。

## 5. 核心数据模型

以下 dataclass 是提案，不是当前实现。

```python
@dataclass
class RequestProgress:
    # 已成功执行并拥有有效 active KV 的逻辑 token frontier。
    num_computed_tokens: int = 0

    @property
    def num_tokens_with_spec(self) -> int:
        return (
            len(self.prompt_token_ids)
            + len(self.output_token_ids)
            + len(self.spec_token_ids)
        )

    @property
    def num_new_tokens(self) -> int:
        return self.num_tokens_with_spec - self.num_computed_tokens


@dataclass(frozen=True)
class KVReservation:
    reservation_id: int
    request_id: int
    start_token: int
    num_tokens: int
    old_reserved_frontier: int
    new_reserved_frontier: int
    newly_allocated_block_ids: tuple[int, ...]


@dataclass(frozen=True)
class ScheduledRequest:
    request_id: int
    num_prompt_tokens: int
    num_computed_tokens: int       # schedule 前的 committed snapshot
    num_scheduled_tokens: int
    token_ids: tuple[int, ...]     # MVP: target snapshot；后续可改增量同步
    block_table: tuple[int, ...]
    reservation_id: int
    needs_sampling: bool
    temperature: float              # MVP: sampling snapshot


@dataclass(frozen=True)
class SchedulerOutput:
    step_id: int
    scheduled_requests: tuple[ScheduledRequest, ...]
    num_scheduled_tokens: dict[int, int]
    total_num_scheduled_tokens: int


@dataclass
class ModelRunnerOutput:
    step_id: int
    sampled_token_ids: dict[int, int]
    executed_request_ids: tuple[int, ...]
```

MVP 在 `ScheduledRequest` 中发送完整 `token_ids`，是为了使 TP worker 的 pickle/shared-memory 路径保持无状态和容易验证。稳定后可仿照 vLLM 的 new/cached request data，把 runner 变成 request-state cache，只同步新增 output/spec tokens 和新增 block IDs；这属于传输优化，不改变 unified contract。

`needs_sampling` 的定义是：本轮 range 末端恰好追上 schedule 时看到的 `target`，且请求类型需要 next-token sampling。未完成的 prompt chunk 不采样。这样才能打破当前“每个 scheduled sequence 必须返回一个 token”的限制。

## 6. 状态机与 waiting/running 语义

### 6.1 状态机（提案）

```text
NEW
  └─ add ─> WAITING(new, no active KV)
                │ prefix lookup + first reservation succeeds
                ▼
             RUNNING(active KV; may still be inside prompt)
                │     │
                │     ├─ chunk commit, computed < target ─> RUNNING
                │     ├─ catch up + sample, target grows ─> RUNNING
                │     └─ EOS / max_tokens ─> FINISHED
                │
                └─ KV pressure / explicit preempt
                      └─> PREEMPTED → WAITING(no active KV, computed reset)

任意有 reservation 的状态
  ├─ execution success ─> commit
  └─ exception/failure ─> rollback 到 schedule 前状态
```

### 6.2 队列语义（提案）

- `waiting`：尚未 admission，当前不持有 request-owned active KV。包括新请求与被抢占请求。它不等价于 prefill。
- `running`：已 admission，持有 active KV/block table。它可以在 prompt 第一个 chunk、prompt 中间 chunk、普通 decode、spec verification 或 output replay 中。
- `finished`：不再调度；active blocks 已 detach，但已发布的 full blocks可以继续以 refcount 0 留在 prefix cache 中等待复用/驱逐。

running-first policy 仍可保留。它产生 decode-first 的效果，是因为大部分已追上 target 的 running request 每轮 `need == 1`；但循环本身只比较 progress，不写 `if decode`。

## 7. 统一 `schedule()` 主循环

### 7.1 伪代码（提案）

```python
def schedule() -> SchedulerOutput:
    step = new_step()
    token_budget = config.max_num_batched_tokens
    scheduled = []

    # A. 已 admission 请求优先。这里没有 prefill/decode 分支。
    i = 0
    while i < len(running) and token_budget > 0:
        req = running[i]
        need = req.num_tokens_with_spec - req.num_computed_tokens
        if need <= 0:
            i += 1
            continue

        n = min(need, token_budget, per_request_chunk_cap(req))
        reservation = kv.reserve_slots(req, req.num_computed_tokens, n)

        while reservation is None:
            victim = select_preemption_victim(exclude=req)
            if victim is None:
                break
            preempt(victim)
            reservation = kv.reserve_slots(req, req.num_computed_tokens, n)

        if reservation is None:
            i += 1
            continue

        scheduled.append(make_scheduled_request(req, n, reservation))
        token_budget -= n
        i += 1

    # B. admission waiting 请求；prefix hit 只推进 frontier。
    skipped = []
    while waiting and token_budget > 0 and len(running) < max_running_reqs:
        req = waiting.popleft()
        cached_blocks, cached_tokens = kv.lookup_prefix(req.token_ids)
        kv.attach_prefix(req, cached_blocks, cached_tokens)
        req.num_computed_tokens = cached_tokens

        need = req.num_tokens_with_spec - req.num_computed_tokens
        n = min(need, token_budget, per_request_chunk_cap(req))
        reservation = kv.reserve_slots(req, req.num_computed_tokens, n)
        if reservation is None:
            kv.detach_request(req)
            req.num_computed_tokens = 0
            skipped.append(req)
            # FCFS 严格模式用 break；吞吐模式可继续看后续请求。
            break

        req.status = RUNNING
        running.append(req)
        scheduled.append(make_scheduled_request(req, n, reservation))
        token_budget -= n

    waiting.prepend_many(skipped)
    assert scheduled, "engine should wait rather than call schedule when no work fits"
    return build_scheduler_output(step, scheduled)
```

### 7.2 policy 与 mechanism 分离

上面默认 running-first + waiting FCFS，保持当前 decode-first mixed scheduling 的产品意图。未来 priority、age、short-prefill bypass 只改变 request 遍历顺序和 `per_request_chunk_cap()`，不能引入新的 prefill/decode 状态或返回类型。

## 8. token budget 与 `max_num_seqs`

### 8.1 token budget（提案）

唯一 GPU token budget 是：

```text
sum(output.num_scheduled_tokens.values()) <= max_num_batched_tokens
```

每个请求的 allocation 为：

```text
need = target - computed
scheduled = min(need, remaining_global_budget, request_chunk_cap)
```

`request_chunk_cap` 建议第一版默认为 `max_num_batched_tokens`，另提供可选 `max_prefill_chunk_tokens` 作为公平性/延迟调优项。这个 cap 可以依据 `need > 1` 的 shape 施加，但不能改变 request 状态类型。

prefix hit 不消费 compute token budget；它只 attach 已验证 KV 并推进 `computed`。KV block reservation 消费 memory capacity，不等于 compute token budget，两者必须分开检查。

### 8.2 `max_num_seqs`（提案）

将现有配置语义收紧为 `max_num_running_reqs`：同时 admission、持有 active KV 的请求上限。为兼容 CLI，字段名第一阶段仍叫 `max_num_seqs`，内部映射为此语义并记录 deprecation note。

单个 `SchedulerOutput` 中的 distinct request 数自然不超过 running 上限。不要再用一个本轮局部 `num_seqs` 同时模糊表达 batch rows 与 KV admission capacity。

## 9. prefix cache：只推进统一 frontier

### 9.1 admission 流程（提案）

1. waiting request 做最长完整 block-chain lookup。
2. lookup 只返回 `VALID_CACHED` full blocks；reserved、部分写入或未 commit blocks 不可命中。
3. attach 增加 refcount，构造 active block table。
4. 设置 `num_computed_tokens = valid_kv_frontier = cached_tokens`。
5. 统一计算 `need = target - computed`，没有 `prefix-prefill` 特殊 schedule 分支。

生成请求还需要一个 logits 边界规则：当前项目不缓存 logits，所以 prefix lookup 最多只能推进到 `target - 1`；必须至少重算最后一个已知 token 才能得到 next-token logits。对 block-aligned 1024-token prompt，即使 cache 中四个 blocks 都存在，也只能 attach 到不超过 position 1022 的最长完整 block 边界，实际 attach 768、重算最后 256。vLLM 的 prefix lookup 同样以 `request.num_tokens - 1` 为 lookup 上界（[`kv_cache_manager.py:302-304`](https://github.com/vllm-project/vllm/blob/9c8e90eb2637a863ca14e47fd436b10ed7ba6536/vllm/v1/core/kv_cache_manager.py#L302-L304)）。测试中所谓“100% prefix hit”必须定义为“所有**可合法复用**的完整 blocks 命中”，不能导致空 query 或凭空 sampling。

当前 block size 是 256（[`Sequence.block_size`](../nanovllm/engine/sequence.py#L14-L16) 与 [`Config.kvcache_block_size`](../nanovllm/config.py#L27-L28)）。MVP 继续只缓存完整 blocks，避免 partial-block hash 与 copy-on-write 的复杂度。

### 9.2 prompt logprobs 与特殊语义

当前项目没有 prompt logprobs，因此无需像 vLLM V1 那样在该功能开启时绕过 prefix cache。若未来加入，它应成为 request 的 cache eligibility 条件，而不是另一套 prefill scheduler。

## 10. 长 prompt 的统一推进示例

给定 prompt 长度 1000、block size 256、prefix hit 512、global budget 每轮只允许该请求 256：

| 时刻 | `computed` | `target` | `need` | `scheduled range` | 结果 |
|---|---:|---:|---:|---|---|
| admission 前 | 0 | 1000 | 1000 | — | waiting，无 active KV |
| prefix attach | 512 | 1000 | 488 | — | 两个 VALID full blocks |
| step 1 reserve | 512 | 1000 | 488 | `[512, 768)`，256 | reserve block 2 |
| step 1 commit | 768 | 1000 | 232 | — | prompt 未追上，不 sampling |
| step 2 reserve | 768 | 1000 | 232 | `[768, 1000)`，232 | reserve/写入 block 3 的前 232 slots |
| step 2 commit + sample | 1000 | 1001 | 1 | — | 用 position 999 的 logits 采样 token 1000 并 append |
| step 3 reserve | 1000 | 1001 | 1 | `[1000, 1001)` | 普通 decode shape，但仍是同一公式 |
| step 3 commit + sample | 1001 | 1002 | 1 | — | 继续生成 |

这个过程不需要 `PREFILL → DECODE` 的 Scheduler 类型切换。唯一变化是第二轮 commit 后 sample 使 `target` 从 1000 增至 1001，下一轮差值自然成为 1。

## 11. range-oriented KV Block Manager 与事务语义

### 11.1 四个必须分开的概念（提案）

1. **computed tokens**：Scheduler 已确认成功执行的逻辑 frontier。
2. **reserved slots**：本轮 forward 获准写入、但尚未确认有效的物理 slots。
3. **valid KV**：forward 成功且与 computed frontier 一致的 active KV。
4. **reusable cache**：已经 commit、完整、带 content hash，可被其他请求 lookup 的 KV block。

它们当前被 `block_table + num_cached_tokens + hash_to_block_id` 混在一起，必须拆开。

### 11.2 block/request 状态（提案）

```python
class BlockState(Enum):
    FREE = auto()
    RESERVED = auto()       # 不可 lookup/evict
    VALID_PRIVATE = auto()  # 已 commit partial block，不可跨请求 lookup
    VALID_CACHED = auto()   # 已 commit full block，可 lookup；可有 active refs

@dataclass
class PhysicalBlock:
    block_id: int
    state: BlockState
    ref_count: int
    content_hash: int | None
    token_ids: tuple[int, ...] | None
    valid_tokens: int

@dataclass
class RequestKVState:
    block_table: list[int]
    valid_kv_tokens: int
    reserved_kv_tokens: int
    active_reservation_id: int | None
```

`VALID_CACHED` 是否正被 request 使用由独立 `ref_count` 表示；它在 `ref_count > 0` 时仍可被其他请求 lookup，但不可 eviction。状态也可以在实现中压缩为 `valid_tokens/content_hash/ref_count` 的组合，不必机械照抄枚举；不变量必须可断言。

### 11.3 API（提案）

```python
lookup_prefix(token_ids) -> PrefixMatch
attach_prefix(request_id, match) -> None
can_reserve(request_id, start_token, num_tokens) -> bool
reserve_slots(request_id, start_token, num_tokens) -> KVReservation | None
commit(reservation_id) -> tuple[int, ...]  # newly published full blocks
rollback(reservation_id) -> None
detach_request(request_id) -> None
```

`reserve_slots` 必须验证 `start_token == valid_kv_tokens == request.num_computed_tokens`，计算 range 覆盖哪些逻辑 blocks，仅为新增 physical blocks 分配内存；如果 range 从一个 active partial block 内继续，则复用其剩余 slots。返回的 reservation 足以生成精确 slot mapping。

### 11.4 commit（提案）

forward、logits selection 与 sampling 全部成功后，Scheduler 才：

1. `kv.commit(reservation)`：将 reserved range 标为 valid；
2. `request.num_computed_tokens += num_scheduled_tokens`；
3. 对刚填满的完整 blocks 计算 chained content hash，并 publish 到 prefix map；
4. 对 `needs_sampling` 的请求 append sampled token，使 target 增长 1；
5. 检查 EOS/max_tokens，必要时 finish/detach。

hash 的 publish 必须发生在有效 KV commit 后。已 commit 的 partial block保持 request-private、`valid_tokens < block_size`、无全局 hash；以后填满时再 publish。

### 11.5 rollback（提案）

任一 model forward、logits 或 sampling 异常时，整步 rollback：

1. `num_computed_tokens` 不变；不 append sampled token；
2. reservation 覆盖的物理内容视为无效，不要求清零；
3. 新分配且不承载旧 valid prefix 的 blocks 释放；
4. 原 active partial block 内被写过但未 commit 的尾部 slots 被逻辑 frontier 屏蔽；
5. 不发布任何新 hash，不改变旧 full block cache entries。

同步 MVP 采用 step-level all-or-nothing：如果 execution policy 把 batch 分成 decode graph 与 extend eager 两个 forward，只有两个都成功才 commit 全部；任何一个失败都 rollback 整步。未来异步执行才需要 request-level completion fence。

### 11.6 refcount 与 eviction（提案）

- attach cached block：`ref_count += 1`，不可 eviction。
- detach/finish/preempt：`ref_count -= 1`；完整 committed block可留为 `VALID_CACHED`，进入 LRU；partial block直接释放。
- allocation 缺块：先用 FREE，再 eviction `VALID_CACHED && ref_count == 0`；绝不驱逐 RESERVED 或 active-ref blocks。
- hash collision：同时校验 chained hash 与 token IDs，延续当前做法。
- duplicate full block：MVP 可以保留 first-writer entry；后提交的重复 block若无 request-private必要，可在 commit boundary 做 canonicalization，但这不是首阶段完成条件。

## 12. preemption 与 resume

### 12.1 preemption（提案）

同步引擎只在没有 in-flight reservation 时选择 victim。流程：

1. 从 running 尾部选择低优先级 victim，不能选择本轮已经 scheduled 的 request。
2. `kv.detach_request(victim)`：释放 active refs；完整 committed blocks 可保留为 reusable cache，partial 尾块释放。
3. `victim.num_computed_tokens = 0`，清空未来的 `spec_token_ids`，状态置 PREEMPTED，并 prepend 到 waiting。
4. 不删除 prompt/output token IDs；它们仍定义 resume 时的 target。

把 computed 重置为 0 是因为它表示“当前 active KV 可证明有效到哪里”。已经留在全局 cache 的部分会在 resume lookup 时重新 attach 并把 frontier推进回来。

### 12.2 resume（提案）

resume 与新请求使用完全相同的 waiting admission：prefix lookup → attach → `need = target - computed` → reserve range。若 prompt 与一部分 output 已形成 full cached blocks，它可以命中到 output 中间；若只有 partial 尾部，便从最后一个 full block 后 recompute。当前没有实现 swap；本设计也不引入 swap。

## 13. Scheduler → ModelRunner 的统一接口

### 13.1 调用链改造（提案）

```python
# llm_engine.py / serve.py
scheduler_output = scheduler.schedule()
try:
    runner_output = model_runner.call("run", scheduler_output)
except BaseException:
    scheduler.rollback_step(scheduler_output.step_id)
    raise
else:
    scheduler.commit_step(scheduler_output, runner_output)
```

不再构造 `all_seqs = prefill_seqs + decode_seqs`，也不再假设每个 scheduled request 都产生 sampled token。

### 13.2 输出契约（提案）

必须满足：

```text
scheduled request IDs
  == SchedulerOutput.num_scheduled_tokens.keys()
  == ModelRunnerOutput.executed_request_ids

total_num_scheduled_tokens
  == sum(num_scheduled_tokens.values())

sampled_token_ids.keys()
  == {r | ScheduledRequest[r].needs_sampling}
```

Scheduler 保留 `step_id -> reservations` 的私有 pending map；runner 只需 reservation ID 用于结果核对，不直接 commit KV allocator 的 CPU state。

## 14. ModelRunner 通用 metadata

### 14.1 `InputBatch`（提案）

```python
@dataclass
class InputBatch:
    request_ids: list[int]               # R
    num_computed_tokens: Tensor          # [R]
    num_scheduled_tokens: Tensor         # [R]
    query_start_loc: Tensor              # [R + 1]
    seq_lens: Tensor                     # [R], computed + scheduled
    input_ids: Tensor                    # [T]
    positions: Tensor                    # [T]
    slot_mapping: Tensor                 # [T]
    block_tables: Tensor                 # [R, max_blocks]
    sample_indices: Tensor               # [num_requests_to_sample]

    # 下面均由 query lengths 派生，只供 attention backend 使用。
    extend_request_indices: Tensor
    extend_token_indices: Tensor
    extend_query_start_loc: Tensor
    extend_seq_lens: Tensor
    decode_request_indices: Tensor
    decode_token_indices: Tensor
    decode_context_lens: Tensor
```

构造规则：对 SchedulerOutput 顺序中的每个 request `i`，令 `c_i = num_computed_tokens`、`n_i = num_scheduled_tokens`：

```text
input_ids_i = token_ids[c_i : c_i + n_i]
positions_i = [c_i, ..., c_i + n_i - 1]
query_start_loc = exclusive cumsum(n_i)
seq_lens_i = c_i + n_i
slot_mapping(position p) = block_table[p // block_size] * block_size + p % block_size
```

`n_i == 1` 是 uniform single-token/decode-shaped candidate；`n_i > 1` 是 extend-shaped candidate。这只是 execution classification。若未来 spec verification 令一个 decode-stage request 的 `n_i > 1`，它自然进入 multi-token verification/extend metadata，无需 Scheduler 新类型。

### 14.2 A/B/C/D 具体例子

设 block size 为 256，SchedulerOutput 中：

- A：`computed=1000, scheduled=1`
- B：`computed=200, scheduled=256`
- C：`computed=4096, scheduled=1`
- D：`computed=768, scheduled=128`

则：

```text
request_ids          = [A, B, C, D]
num_computed_tokens  = [1000, 200, 4096, 768]
num_scheduled_tokens = [1, 256, 1, 128]
query_start_loc      = [0, 1, 257, 258, 386]
seq_lens             = [1001, 456, 4097, 896]

input_ids = concat(
    A.tokens[1000:1001],
    B.tokens[200:456],
    C.tokens[4096:4097],
    D.tokens[768:896],
)

positions = concat(
    [1000],
    [200, 201, ..., 455],
    [4096],
    [768, 769, ..., 895],
)
```

若 `BT_X[j]` 表示 X 的第 j 个 physical block，则 slot mapping 分段为：

```text
A: [BT_A[3] * 256 + 232]
B: [BT_B[p // 256] * 256 + p % 256 for p in 200..455]
C: [BT_C[16] * 256 + 0]
D: [BT_D[p // 256] * 256 + p % 256 for p in 768..895]
```

`block_tables` 是 `[BT_A, BT_B, BT_C, BT_D]` 按最长行 pad `-1`。派生 attention groups：

```text
decode_request_indices = [0, 2]       # A, C
decode_token_indices   = [0, 257]
decode_context_lens    = [1001, 4097]

extend_request_indices = [1, 3]       # B, D
extend_token_indices   = [1..256, 258..385]
extend_query_start_loc = [0, 256, 384]
extend_seq_lens        = [456, 896]
```

对 paged extend attention，key lengths 是 `[456, 896]`，所以相应 `cu_seqlens_k = [0, 456, 1352]`；query `cu_seqlens_q = [0, 256, 384]`。所有 K/V 先按统一 `slot_mapping` 写入 reservation slots，再由 attention 读取 committed prefix 加本轮新 KV。

`sample_indices` 不是固定 `[每个 request 的最后 query]`。只有其 scheduled range 追上 target 的请求才加入；若 A/C 是 decode、B 尚未完成长 prompt、D 的 128-token chunk刚好完成 prompt，则它是 `[0, 257, 385]`，分别对应 A、C、D 的最后 hidden state。

## 15. Attention、KV 读写与 mixed execution

### 15.1 metadata context（MVP 已实现）

当前 [`AttentionMetadata`](../nanovllm/utils/context.py) 只描述由本轮 token allocation 派生的 execution groups。短期仍通过 global context 传递以避免修改所有 layer signature，但字段不包含 Scheduler 的 prefill/decode request 类型：

```python
@dataclass
class AttentionMetadata:
    slot_mapping: Tensor | None
    num_extend_tokens: int
    extend_cu_seqlens_q: Tensor | None
    extend_cu_seqlens_k: Tensor | None
    max_extend_seqlen_q: int
    max_extend_seqlen_k: int
    extend_block_tables: Tensor | None
    single_context_lens: Tensor | None
    single_block_tables: Tensor | None
    logit_indices: Tensor | None
```

[`UnifiedInputLayout`](../nanovllm/engine/model_runner.py) 将 `num_scheduled_tokens > 1` 的 request 排在连续 extend group，将 `num_scheduled_tokens == 1` 的 request 排在连续 single-token group，并显式保存 `logit_token_indices` 与 sampling request 映射。这个重排只属于执行层；SchedulerOutput 仍保持 request-level token allocation contract。

### 15.2 一次 forward 还是多个 forward

统一 Scheduler 与 forward 数量正交：

- **heterogeneous eager 策略**：当前实现将全部 input tokens 按连续 extend group、single-token group 拼接后执行一次完整 model forward；每个 Attention 层按 `num_extend_tokens` 切片，分别调用 varlen extend 与 paged single-token operator，再按同一 execution order 拼接。无需在每层 gather/scatter 回原 SchedulerOutput 顺序，request/logits 对应关系由显式 indices 保留。
- **decode-graph split 策略**：ModelRunner 从同一个 SchedulerOutput 派生两个 execution groups，extend eager 一次、single-token CUDA Graph replay 一次；这是两个完整 model forward，但 Scheduler 仍是 unified。
- **piecewise graph 策略**：逻辑上一次模型调用，支持的非-attention片段 graph replay，attention 或不支持的 op eager。

因此，文档与指标必须分别报告 `scheduler_batch_count`、`model_forward_count` 和 `attention_kernel_group_count`，不能把“一个 SchedulerOutput”误称为“一次 forward”。

### 15.3 KV 写入与读取（MVP 已实现）

[`store_kvcache`](../nanovllm/layers/attention.py#L94-L165) 可继续按 flat `slot_mapping` 写所有 token，`-1` 只用于 graph padding。读取侧：

- single-token group 使用 `single_block_tables + single_context_lens` 调 paged decode attention；
- extend group使用其 rows 的 block tables、query/key cumulative lengths 调 paged varlen attention；
- 两组 operator 输出按 execution group order 拼接，`logit_indices` 再选择每个 request 本轮最后一个 hidden state。

当前 unified 路径先按统一 `slot_mapping` 写本轮 K/V，再让 extend/single-token 两组从 paged cache 读取；因此 `computed > 0` 的后续 chunk 会自然读取 prior KV。Qwen3-MoE smoke 额外从同一份 decode-prefix KV 比较 heterogeneous eager 与 unified disjoint eager 的完整 logits，并报告最大/平均误差与 top-1 是否一致。

## 16. CUDA Graph 三种策略与建议

vLLM 官方 CUDA Graph 设计将 batch 区分为 uniform decode 与 non-uniform prefill/mixed，并支持 `NONE`、`PIECEWISE`、`FULL`、`FULL_DECODE_ONLY`、`FULL_AND_PIECEWISE`；dispatcher 依据 batch descriptor 和 backend capability 选择 graph 或 eager（[官方设计](https://docs.vllm.ai/en/stable/design/cuda_graphs/)）。mini-vLLM 不应一次性复制全部框架，但应采用相同的“execution dispatcher，不污染 Scheduler”边界。

### 16.1 策略 A：heterogeneous batch 全 eager

行为：一个 SchedulerOutput、一次完整 model forward；只要存在任一 `n_i > 1`，整批 eager。

优点：改动最小、数值顺序接近当前 mixed、最适合先验证 unified correctness。缺点：与当前一样，混入的 extend token 会使同行所有 decode token丢失 decode graph replay。

### 16.2 策略 B：decode graph + extend eager split

行为：SchedulerOutput 保持统一；runner 按 `n_i == 1` 与 `n_i > 1` 派生两组。decode 组命中已有 batch-size graph，extend 组 eager，最后按 request ID 合并 logits/samples。

优点：实现成本可控，立即保护 online mixed 场景中的 decode graph。缺点：heterogeneous step 有两个完整 model forwards，增加 launch、collective 与权重读取开销；TP 时两组的执行顺序必须所有 rank 一致；事务 commit 必须等待两组都成功。

### 16.3 策略 C：graph-aware/piecewise/full heterogeneous

行为：引入 `BatchDescriptor(padded_num_tokens, num_requests, max_query_len, uniform)` 与 capability dispatcher；可支持 piecewise graph，长期再评估 full heterogeneous capture。

优点：保留单次逻辑 model execution 并扩大 graph 覆盖。缺点：当前 global Context、动态 Python list、不同 attention backend、MoE 动态路由和 TP collectives 都使捕获矩阵明显复杂；需要较多 GPU 实测，不能只靠源码设计保证收益。

### 16.4 推荐顺序（提案）

1. **正确性 MVP**：策略 A。先完成 progress、range KV、SchedulerOutput、通用 metadata，并用 eager 对齐 logits。
2. **可部署性能 MVP**：策略 B，作为 `execution_policy="auto"` 的第一个 dispatcher rule；纯 decode 继续 graph，heterogeneous batch 在 decode 数达到可配置/实测阈值时 split，否则单 eager。
3. **长期方案**：策略 C 的 piecewise graph。只有在 A800/目标 GPU 上记录 capture memory、forward 次数、TP 行为、TTFT/ITL/throughput 后，才考虑 graph-aware scheduling。

不推荐第一版由 Scheduler 为 graph 命中而拒绝本可调度的 prompt chunk。graph-aware scheduling 是 policy 层的后续成本模型，必须同时比较 decode graph 收益与因延迟 prefill导致的 TTFT/吞吐损失。

### 16.5 性能与复杂度 trade-off（提案）

| 决策 | 主要收益 | 主要成本/风险 | 判定依据 |
|---|---|---|---|
| 统一 progress state | 消除两套 Scheduler/KV 分支，功能组合自然 | request/KV invariant 更严格 | CPU 状态机测试 |
| chunked prefill | 降低 head-of-line blocking，填满 token budget | forward 次数和中间 KV residency 增加 | TTFT、吞吐、chunk count |
| self-contained SchedulerOutput | TP 同步简单、容易 debug | 每步序列化 token IDs/block table | IPC bytes/step；后续增量化 |
| heterogeneous single eager | 一个 model forward，逻辑简单 | mixed 中 decode graph 覆盖为 0 | eager decode tokens、ITL |
| graph/eager split | 保护 decode replay | 两次权重遍历/collective，事务更复杂 | decode 数阈值的 break-even |
| full-block-only cache | hash/refcount/rollback清晰 | partial tail 在 preempt 后需重算 | hit rate 与 recompute tokens |
| step-level transaction | 同步引擎故障语义清楚 | split execution 一组失败会重算全步 | failure test；未来再细化 |

复杂度预算应优先放在 correctness boundary：progress、range reservation 和 metadata。piecewise graph、partial-block reuse、async fence 都必须由测量证明收益后再引入。

## 17. speculative decoding 与其他 workload 的映射

当前 [`SamplingParams`](../nanovllm/sampling_params.py#L4-L11) 与整个仓库均没有 speculative decoding；本次 MVP 明确不实现。

六类 workload 在 Scheduler 中没有不同 request 类型，只是 frontier 与本轮 range 不同：

| workload | schedule 前状态 | 统一 allocation | execution 派生 |
|---|---|---|---|
| pure prefill | `computed=0, target=prompt_len` | `n=min(target, budget)` | 通常 `n>1`，extend-shaped |
| partial prefill | `0<computed<prompt_len` | `n<=(prompt_len-computed)` | paged extend，读取 prior KV |
| prefix-hit extend | lookup 后 `computed=hit_tokens` | 对未命中 suffix 分配 `n` | paged extend，key length 为 `computed+n` |
| ordinary decode | `computed>=prompt_len, target=computed+1` | 通常 `n=1` | uniform single-token candidate |
| mixed | 多个 request 的 `n` 同时存在 | 同一个 `{request_id: n}` | runner 派生 single-token/extend groups |
| future speculative decode | target 额外包含 draft tokens | 可能 `n>1` | verification-shaped；需要 accepted-count contract |

即使一个 1-token prompt 的 `n==1`，execution 也可把它视为 uniform single-token shape；是否需要 sampling 则由“本轮是否追上 target”决定，而不是由 decode 标签决定。

但统一抽象应预留：

```text
target = len(prompt_tokens) + len(output_tokens) + len(spec_token_ids)
need = target - computed
```

draft tokens 已经是“已知、待验证”的 input range，因此可用同一 allocation 调度多个 token。verification 结果可能只接受前 k 个：ModelRunnerOutput 需要未来增加 accepted count；Scheduler 在 commit 后截断 rejected spec tokens、append accepted/sample token，并使 computed frontier 与保留 KV 对齐。这里涉及部分 commit/回收尾部 reservation；在真正实现 spec 前，不应假装现有 all-or-nothing reservation 已覆盖它。

其他映射：

- prefix cache：attach valid KV，直接推进 computed。
- chunked prefill：`scheduled < need`。
- ordinary decode：通常 `need == scheduled == 1`。
- preemption/recompute：computed 重置后，target 保留；resume cache hit 再推进。
- future jump decoding：一次性向 target 追加多个已知 token；Scheduler 公式不变。

## 18. 必须持续断言的不变量与失败语义

### 18.1 request/progress invariants（提案）

```text
0 <= num_computed_tokens <= num_tokens_with_spec <= max_model_len
RUNNING => kv_state exists
WAITING/PREEMPTED => no active request-owned block refs
FINISHED => no reservation and no active request-owned block refs
num_scheduled_tokens > 0
computed_snapshot + scheduled <= target_snapshot
```

### 18.2 KV invariants（提案）

```text
kv.valid_kv_tokens == request.num_computed_tokens
kv.reserved_kv_tokens >= kv.valid_kv_tokens
no reservation => reserved_kv_tokens == valid_kv_tokens
block_table covers ceil(reserved_kv_tokens / block_size) blocks
reusable hash entry => full block && committed valid && not RESERVED
ref_count > 0 => block cannot be evicted
rollback never changes old valid prefix or old hash entries
```

### 18.3 SchedulerOutput/runner invariants（提案）

```text
sum(num_scheduled_tokens) == total_num_scheduled_tokens <= token budget
len(request_ids) <= max_num_running_reqs
query_start_loc[-1] == input_ids.numel() == positions.numel()
slot_mapping.numel() == input_ids.numel()
seq_lens == num_computed_tokens + num_scheduled_tokens
sample_indices only point to the last token of a request range
```

### 18.4 异常边界（提案）

- input preparation 在 GPU 写入前失败：直接 rollback。
- 某一层 forward 或 collective 失败：设备状态可能被部分写入，但 reservation 未 commit，逻辑上全部无效并 rollback。
- logits/sampling 失败：同样 rollback；下轮重算本 range。
- commit CPU bookkeeping 失败：视为 fatal engine error，不继续调度；此处必须让 mutation 顺序可恢复或在 debug build 预先验证所有条件。
- 用户 abort 发生在同步 forward 中：当前引擎没有并发 scheduler mutation；未来 async 必须用 step fence，不能释放 in-flight blocks。

## 19. 测试与验证策略

当前环境没有可用 GPU，因此本设计阶段只做源码研究；以下是实施后的验证计划，不能把未运行项写成已验证。

### 19.1 CPU 单元测试（必须先落地）

新增：

- `tests/test_sequence_progress.py`
  - target/computed/need；sample 后 target 增长；边界断言。
- `tests/test_unified_scheduler.py`
  - pure long prompt、多轮 chunk、running-first mixed、budget 精确耗尽、`max_num_seqs` admission、waiting head blocked、finish。
  - 1000/512/256/232/1 的逐轮 golden trace。
  - preemption 后 computed reset、resume prefix lookup、output replay。
- `tests/test_block_manager_transactions.py`
  - reserve/commit/rollback；partial active block继续 append；full block只在 commit 后可 lookup；refcount；LRU eviction；hash collision token check。
  - forward fault injection 后 prefix lookup 绝不能命中未计算 block。
- `tests/test_scheduler_output.py`
  - dict/total/request IDs/sample set 契约。
- `tests/test_model_runner_metadata.py`
  - A/B/C/D 的 input ranges、`query_start_loc`、positions、slot mapping、block tables 和 derived groups 全部精确匹配。

对 Scheduler 与 block manager 做随机 property tests：每轮随机 add/schedule/commit/rollback/preempt/finish，持续断言第 18 节不变量。
语义测试矩阵还必须逐项覆盖：

| case | 核心检查 |
|---|---|
| pure prefill / pure decode / mixed | 同一输出协议；range 无重叠；sample set 正确 |
| long prompt chunking | 每轮不超 budget；frontier 连续；中间 chunk 不采样 |
| prefix 0% / partial / 100% eligible hit | 命中 full valid blocks 不重算；至少保留一个 logits-producing range |
| KV 紧张 | reservation 失败不推进 frontier；合法 victim 被 preempt |
| preemption/resume | active refs 释放；resume 由 lookup 恢复，不靠 request 类型切换 |
| 多请求不同长度 | query_start_loc/seq_lens 与每个 range 精确对应 |
| fairness / starvation | 长 prompt 在既定 policy 上界内持续取得 token；blocked head 的行为符合配置 |
| token budget / max_num_seqs | 分别验证 compute 上限与 admission 上限，不能混为一个计数 |
| EOS / max_tokens | sample commit 后立即 finish；无下一轮 reservation |
| CUDA Graph on/off | logits 一致；pure decode replay；heterogeneous fallback/split reason 正确 |

### 19.2 GPU correctness（有 GPU 后）

1. 单请求 unchunked eager 与 chunked eager 的最终 token/logits 对齐；固定随机种子或用 `run_with_logits()`。
2. prefix hit 与无 cache recompute 对齐。
3. pure decode eager 与 decode graph 对齐。
4. heterogeneous single-forward eager 与 disjoint eager 对齐。
5. split decode-graph + extend-eager 与 single-forward eager 对齐。
6. 随机非连续 block tables、跨 block chunk、partial block continuation、GQA、FP16/BF16。
7. TP>1 两个 execution groups 的 collective 顺序一致，不死锁。

### 19.3 workload/performance（有 GPU 后）

`bench_mixed.py` 已输出 scheduled tokens、request count、extend/single-shaped tokens、model forward count、graph replay decode tokens、eager decode/extend tokens、preemption、prefix hits、rollback 和 initial/late cohort timing。仅使用 Qwen3-MoE 时比较：

- 移植到当前 Qwen3-MoE runner 的 pre-Lyyca `2f214426` `PrefillFirstScheduler` policy baseline；
- unified heterogeneous eager；

两侧固定相同模型权重、kernel backend、eager 执行、请求到达 trace、采样参数和
GPU，分别记录 TTFT、ITL/TPOT、吞吐、scheduled tokens、forward 次数、prefix
hit 与 preemption。该 scheduler policy A/B 显式强制 eager，所以 graph replay
decode tokens 应为 0；这不影响 scheduler policy A/B，只表示不能据此评价策略 B
的 CUDA Graph 收益。Qwen3-MoE pure-decode graph correctness 由独立 smoke 验证，
不能把两项实验混为一组。

### 19.4 2026-08-28 Qwen3-MoE A800 实测

本轮只评价 scheduler policy，不评价 CUDA Graph。环境为 NVIDIA A800 80GB PCIe（driver 590.48.01）、PyTorch 2.5.1+cu124、CUDA runtime 12.4、单卡 TP=1；模型为本地 Qwen3-30B-A3B-GPTQ-Int4，相关模型 backend 均使用已经通过 smoke 的 CUTLASS 路径。源码基线为 `bdbc0e551f48970f0092549cca191614a3d59428` 加本文尚未提交的 scheduler A/B 改动。

可复现命令：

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

原始逐 step/逐请求结果保存在 [scheduler_ab_qwen3_moe_a800_20260828.json](./scheduler_ab_qwen3_moe_a800_20260828.json)。两侧 workload 完全相同：8 个真实文本请求、2097 个输入 token、128 个输出 token，step 0 提交 4 个请求、step 2 提交 4 个请求。

| policy | extend/heterogeneous/single steps | forwards | prefix hit | graph replay decode | eager decode / extend | output tok/s | initial ITL p99 | late TTFT p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prefill_first` | 2 / 0 / 16 | 18 | 1 req / 256 tok | 0 | 120 / 1841 | 27.6541 | 0.6745 s | 0.4531 s |
| `unified` | 1 / 1 / 16 | 18 | 1 req / 256 tok | 0 | 120 / 1841 | 27.4761 | 0.4590 s | 0.4590 s |

可以作为实现证据的结构性结论：

- 在 late-arrival step 2，`prefill_first` 只执行 709 个 eager extend token、执行 0 个 incumbent decode token；`unified` 在同一个 heterogeneous eager forward 中执行相同 709 个 extend token和 4 个 incumbent decode token。
- 两侧都是 18 次 model forward、同为 120 个 eager decode token和 1841 个 eager extend token；prefix hit 也同为一个完整 256-token block，preemption/rollback 均为 0。因此本 case 比较的是 token 放在哪一轮，而不是总工作量或 KV 复用量不同。
- 所有 18 个 step 的 reason 都是 `eager_enforced`，graph replay decode tokens 为 0。这验证了 dispatcher 指标真实反映该次显式 eager 配置，也再次说明该数据不能证明 CUDA Graph 策略有效。

本机这一次 warmup 后测量中，unified 的 initial-cohort ITL p99 为 baseline 的 0.6806（减少 0.2155 s），但 output throughput 为 baseline 的 0.9936，late TTFT 增加约 0.0059 s。它说明该 workload 下 unified 消除了“late prefill 整轮跳过 incumbent decode”造成的最长间隔，但没有证据支持总体吞吐提升；这些时延/吞吐数字是单机单次样本，必须通过多 seed、多重复和交替运行顺序后才能形成稳定性能结论。

### 19.5 2026-08-29 Qwen3-MoE pure-decode CUDA Graph 实测

本轮只验证 pure-decode CUDA Graph correctness，不评价策略 B split 的性能。环境仍
为 NVIDIA A800 80GB PCIe、PyTorch 2.5.1+cu124、CUDA runtime 12.4、TP=1，模型
为本地 Qwen3-30B-A3B-GPTQ-Int4。为隔离 capture 变量，模型投影、norm、RoPE、
router、dispatch、grouped expert 和 combine 使用 CUTLASS，decode attention 使用
FlashAttention，KV write 使用 Triton；CUTLASS decode attention + graph 仍未开放。

真实 capture 首先暴露了两类 device-to-host validation：Q/K norm + RoPE 对 positions
执行 `.item()`，MoE dispatch/grouped expert/combine 对 router 结果与静态 GPTQ
metadata 执行 `.item()`、`.cpu()` 或 `torch.equal()`。修复后 eager 仍执行完整
value validation；capture 只跳过需要 host sync 的 value check，shape、dtype、device
等结构检查仍保留。该信任边界只依赖 scheduler 生成的 positions、router/dispatch
生成的 routing metadata，以及已经在 eager warmup 验证过的静态模型权重。

可复现命令：

```bash
/root/miniconda3/bin/python scripts/run_qwen3_moe_cudagraph_smoke.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --batch-sizes 1 2 4 \
  --max-model-len 64 \
  --gpu-memory-utilization 0.5 \
  --summary-json docs/qwen3_moe_cudagraph_a800_20260829.json
```

原始结构化结果保存在
[qwen3_moe_cudagraph_a800_20260829.json](./qwen3_moe_cudagraph_a800_20260829.json)。
每个 batch size 使用两个不同 decode token，共 6 组 eager/replay 对照：

- 6/6 组 `passed=true`，完整 logits 的 max/mean absolute error 均为 0；
- 6/6 组所有层的新 KV slot bitwise equal，KV max/mean error 均为 0；
- `bs=1/2/4` 分别命中同 shape graph，`graph_replay_decode_tokens` 分别为
  1/2/4，`model_forward_count=1`；
- eager reference 均报告 `eager_enforced`，graph candidate 均报告
  `decode_graph`；capture 前后 graph 对象 ID 不变，没有重新 capture。

这证明当前 Qwen3-MoE pure decode 能真实 replay，消除了策略 B correctness 的模型
阻塞条件；它不证明 heterogeneous split 有收益。后续 19.6 节继续验证同一
`SchedulerOutput` 派生的双 forward、logits/KV 对齐和 online late-arrival pilot。

### 19.6 2026-08-29 Qwen3-MoE heterogeneous split 实现与 pilot

策略 B 现在作为显式 opt-in `execution_policy="split_graph_eager"` 实现；
SchedulerOutput、KV reservation 和整步 commit/rollback 均不改变。Runner 对
heterogeneous layout 的连续分组点切开输入：extend 组先执行 eager，single-token
组再 replay 已捕获的 decode graph，最后按原 execution order 合并 logits。若
`enforce_eager=True`，仍然整批 eager；若没有覆盖 decode 数量的 graph，整批
回退 eager 并报告 `eager_graph_unavailable`。默认策略仍为
`single_forward`，尚未根据成本模型自动选择 split。

真实 Qwen3-MoE correctness 命令：

```bash
/root/miniconda3/bin/python scripts/run_qwen3_moe_cudagraph_smoke.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --batch-sizes 1 2 4 \
  --split-extend-tokens 3 \
  --max-model-len 64 \
  --gpu-memory-utilization 0.5 \
  --summary-json docs/qwen3_moe_split_graph_eager_a800_20260829.json
```

原始结果保存在
[qwen3_moe_split_graph_eager_a800_20260829.json](./qwen3_moe_split_graph_eager_a800_20260829.json)。
`decode batch=1/2/4 × 2` 个输入变体共 6 个 heterogeneous case 全部通过：
single-forward eager 与 split 的完整 logits、Top-1、所有层 decode KV 和 extend
KV 均一致，max/mean absolute error 都为 0；split 指标分别报告 2 次 model
forward、1/2/4 个 graph replay decode token、3 个 eager extend token和无 fallback。

随后使用固定 unified Scheduler 做一次 online late-arrival pilot。两侧均为 8 个
真实文本请求、prompt=128、output=8、初始 4 个请求、step 2 到达另外 4 个请求、
token budget=256、max running=8、无 benchmark warmup；模型、kernel、随机种子
和调度 step shape 完全相同，最终 completion token IDs 也完全相同。仅切换
`execution_policy`。原始结果分别保存在
[qwen3_moe_execution_single_forward_a800_20260829.json](./qwen3_moe_execution_single_forward_a800_20260829.json)
和
[qwen3_moe_execution_split_graph_eager_a800_20260829.json](./qwen3_moe_execution_split_graph_eager_a800_20260829.json)。

可复现命令（两次 fresh process，运行顺序为 single 后 split）：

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

| 指标 | single forward | split graph/eager |
|---|---:|---:|
| output tokens/s | 20.3421 | 18.3555 |
| model forwards | 12 | 16 |
| graph replay decode tokens | 39 | 56 |
| eager decode tokens | 17 | 0 |
| heterogeneous wall time | 1.2446 s | 1.7263 s |
| initial ITL p99 | 0.3350 s | 0.4543 s |
| late TTFT p99 | 0.9202 s | 1.2813 s |

split 确实保护了 heterogeneous step 中的 17 个 decode token，使其全部 replay，
但 4 个 heterogeneous step 各增加一次完整 Qwen3-MoE forward；本 case 中
output throughput 下降约 9.8%，heterogeneous wall time 增加约 38.7%。这与
当前 MoE 执行结构一致：第二个 forward 会再次遍历全部 48 层，并重新执行每层
router、dispatch、grouped expert、combine，而不是只支付 decode attention graph
开销。

该结果是单机、单 seed、单次且无 workload warmup 的 pilot，不能推出 split 在所有
batch/extend shape 下都更差，也不能据此设置自动阈值。它足以否定“只要 graph
覆盖率提高就应默认 split”，因此当前保持 opt-in。下一步需要交替运行顺序、多重复，
并扫描 decode request 数与 extend token 数，建立 A800 上的 break-even 曲线后再
决定是否加入 `auto` 阈值。

## 20. 分阶段迁移计划、文件清单与完成标准

### Phase 0：characterization 与保护网

改动：只加测试与可观测性，不改行为。

- 新增当前 Scheduler、BlockManager、mixed forward、decode graph gate 的 characterization tests。
- 为 schedule step 记录 prefill/decode counts、token counts、graph/eager decision。

兼容性：完全兼容。风险：部分 runner 测试需 GPU；CPU 测试通过 fake runner/block pool 隔离。

完成标准：当前行为、已知缺陷和 graph 冲突范围都有可重复 golden test；现有 dirty worktree 中与本重构无关的 MoE 文件不触碰。

### Phase 1：引入 progress model，不改执行接口

文件：

- 修改 `nanovllm/engine/sequence.py`：拆分 prompt/output tokens，引入 `num_computed_tokens`、`spec_token_ids` 空列表、target/need properties；更新 pickle state。
- 修改 `nanovllm/engine/scheduler.py`：先通过兼容 adapter 在现有整段 prefill/decode成功后更新 frontier。
- 新增 `tests/test_sequence_progress.py`。

兼容性：`prompt_token_ids/completion_token_ids/last_token` 属性保持；旧进程与新进程不得混用不同 pickle schema，启动时统一版本。

风险：若把 `num_cached_tokens` 误当 computed，会产生重复跳过 prompt。完成标准：明确两个字段独立，旧生成结果不变。

### Phase 2：事务型 range KV manager

文件：

- 重写 `nanovllm/engine/block_manager.py` 的公开 API；保留 hash 算法。
- 修改 `nanovllm/engine/sequence.py`：block table ownership移至 `RequestKVState` 或保留只读代理。
- 新增 `tests/test_block_manager_transactions.py`。

兼容 adapter：暂时用 `allocate_full_prompt()` 与 `reserve_one_decode()` 包装 `reserve_slots()`，让旧 Scheduler 可运行；adapter 在 Phase 4 删除。

风险：refcount、重复 hash、partial block rollback。完成标准：fault injection 与随机状态机测试全部通过，未 commit block不可 prefix hit。

### Phase 3：统一 Scheduler 与 SchedulerOutput

文件：

- 重写 `nanovllm/engine/scheduler.py::schedule()` 为第 7 节主循环。
- 新增 `nanovllm/engine/scheduler_output.py`，放置 `ScheduledRequest/SchedulerOutput/ModelRunnerOutput`。
- 修改 `nanovllm/config.py`：明确 `max_num_seqs` admission语义；增加可选 `max_prefill_chunk_tokens`。
- 新增 `tests/test_unified_scheduler.py`、`tests/test_scheduler_output.py`。

兼容性：短期提供 `scheduler_backend="legacy"|"unified"` 仅用于 A/B 验证，默认先 legacy；unified 达到完成标准后切默认并在下一 phase 删除 legacy。不要长期维护双实现。

风险：公平性、head-of-line policy、KV pressure 下无 request 能 fit。完成标准：pure prefill/decode/mixed 都由 `{request_id: n}` 输出；源码中 schedule 不再生成 `prefill_seqs/decode_seqs`。

### Phase 4：通用 ModelRunner metadata 与 Attention

文件：

- 修改 `nanovllm/engine/llm_engine.py::step/generate_stream` 与 `serve.py::generation_loop`，接入 schedule/run/commit/rollback。
- 重写 `nanovllm/engine/model_runner.py::_prepare_run/run`，引入 `InputBatchBuilder`；删除三条 typed preparation path。
- 修改 `nanovllm/utils/context.py` 为 `AttentionMetadata`。
- 修改 `nanovllm/layers/attention.py::forward()`，使用 derived gather/scatter groups。
- 修改模型 logits selection，使其只消费 `sample_indices`。
- 新增 `tests/test_model_runner_metadata.py` 与 GPU logits integration tests。

兼容性：`ModelRunner.run_with_logits()` 改接 SchedulerOutput 或提供 test-only builder；TP worker call 的参数变为单对象。

风险：ragged indices、causal mask、sample row 对齐、不同 rank order。完成标准：chunked/prefix/mixed logits 与 disjoint reference 对齐；全链路不再出现 typed Scheduler output。

### Phase 5：CUDA Graph dispatcher

文件：

- 修改 `nanovllm/engine/model_runner.py::run_model/capture_cudagraph`，引入 `BatchDescriptor` 与 `ExecutionPlan`。
- 复用现有 decode graph，加入策略 A/B 自动选择与统计。
- 新增 graph routing unit tests 与有 GPU的 replay correctness tests。

兼容性：`enforce_eager=True` 始终强制策略 A；默认 auto 在没有已捕获 shape 时安全回退 eager。

风险：split 双 forward 开销、TP collective order、graph padding污染 slot mapping。完成标准：纯 decode 命中率不回退；mixed 中被 split 的 decode tokens 确实 replay；所有 fallback 有明确 reason metric。

当前进度：dispatcher、策略 A、opt-in 策略 B 与指标均已实现；`PrefillFirstScheduler` 与 unified 的 Qwen3-MoE eager policy A/B 已完成一次 A800 归档测量；Qwen3-MoE 的 FlashAttention decode + Triton KV write 已完成 `bs=1/2/4` pure-decode replay 和 heterogeneous split 正确性验证。首次 online pilot 显示 split 在该 workload 上回退，因此默认仍是 `single_forward`，尚未实现自动 break-even 阈值；CUTLASS decode attention graph 当前没有实现。

### Phase 6：切默认、删除 legacy（已完成）

删除：

- `Scheduler.mixed_batch`
- tuple typed return
- `prepare_prefill/prepare_decode/prepare_mixed`
- `Context.is_prefill/num_prefill_tokens/prefill_block_tables`
- BlockManager 的 full-prompt/decode adapter
- 临时 `scheduler_backend="legacy"`
- server 对 `scheduler.mixed_batch` 的直接探测（当前见 [`serve.py:132-136`](../serve.py#L132-L136)）

文件：更新 `bench.py`、`bench_mixed.py`、scheduler smoke script、server 参数与 README/CLI 帮助，并删除上述 legacy symbols。

兼容性：这是唯一有意移除内部接口的阶段；先发布一轮 deprecation warning，确认仓库内外调用者均已迁移后再删除。公开 `LLM.generate/generate_stream` 的返回语义保持不变。

独立测试：全仓静态搜索 legacy symbols；offline、streaming、HTTP server、TP smoke；legacy/unified golden output 最后一轮对比。

风险：遗漏脚本直接访问 `scheduler.mixed_batch`，或 benchmark 仍用正负 token 数推断 step type。应改为读取统一 step metrics。

完成标准：全仓不存在旧 typed contract；所有入口 smoke 通过；有 GPU时完成策略 A/B 指标对比并记录默认值依据。

### Phase 7：后续能力，不阻塞 unified 完成

- speculative decoding 的 partial commit/accepted-token contract；
- priority/fair scheduling；
- piecewise CUDA Graph；
- runner-side request state cache，减少完整 token/block table 传输；
- async scheduling 与 reservation fences；
- partial-block prefix caching（只有收益证据充分时）。


文件/函数：按选中的能力分别扩展 `sequence.py` 的 spec state、`scheduler_output.py` 的 verification result、`scheduler.py` 的 policy、`block_manager.py` 的 partial commit/fence，以及 `model_runner.py` 的 graph dispatcher；不预先创建空抽象。

兼容性：每项能力使用独立 experimental switch，默认关闭；不得重新引入 typed prefill/decode Scheduler output。

独立测试：spec accepted/rejected token golden cases、priority starvation bound、piecewise/eager logits、async abort/preempt fence、partial-block collision/CoW。

风险：spec partial commit 与 async execution 会改变 Phase 2 的 step-level transaction；piecewise graph 和 partial cache 都可能增加内存而没有端到端收益。

完成标准：只有被实际启用的子能力需要完成；每项均须通过 correctness、failure injection 和目标 GPU measurement，且不破坏第 18 节 invariant。

### 最终文件/函数变更总表

| 文件 | 主要变更 |
|---|---|
| `nanovllm/engine/sequence.py` | `RequestProgress`、token target、移除 cached-as-progress |
| `nanovllm/engine/scheduler_output.py` | 新增统一跨层 dataclasses |
| `nanovllm/engine/scheduler.py` | 单一 progress loop、budgets、commit/rollback、preemption |
| `nanovllm/engine/block_manager.py` | range reserve、valid/publish、transaction、eviction |
| `nanovllm/engine/llm_engine.py` | 单对象 schedule/run/update 调用链 |
| `serve.py` | generation loop 与 unified output 接口，删除 mixed 开关直连 |
| `nanovllm/engine/model_runner.py` | `InputBatchBuilder`、sample indices、execution dispatcher |
| `nanovllm/utils/context.py` | 通用 `AttentionMetadata` |
| `nanovllm/layers/attention.py` | derived extend/decode groups、paged chunked reads |
| `nanovllm/config.py` | budget/admission/chunk/execution policy 的明确语义 |
| `tests/test_*scheduler*` 等 | CPU 状态机、metadata golden、GPU correctness/graph routing |

### 设计取舍总结

本方案吸收 vLLM V1 最重要的结构——request-level computed/target/scheduled token allocation——但不复制其当前所有复杂功能，也不照搬其乐观推进时序。对 mini-vLLM，显式 KV transaction 更符合当前同步引擎，且能修复“hash 在 forward 前发布”的正确性缺口。

最关键的架构边界是：**Scheduler 统一 token progress，ModelRunner 派生 workload shape，Attention 选择 kernel，CUDA Graph dispatcher 选择 execution plan。** mixed batching 是这个架构自然产生的一种 batch composition；它本身不是 unified scheduler 的定义。
