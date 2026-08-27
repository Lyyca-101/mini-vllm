# nano-vLLM 简历素材

本文档用于沉淀 nano-vLLM 项目的简历素材。后续每次做完 engine、scheduler、serving、benchmark、kernel 相关改进，都先更新这里，再提炼到正式简历。

## 项目定位

- 项目名称：nano-vLLM 轻量级大模型推理引擎
- 技术栈：Python、PyTorch、Triton、CUDA Graph、torch.compile、Sanic、GuideLLM
- 项目方向：LLM 推理引擎、离线推理、OpenAI-compatible serving、continuous batching、scheduler、KV cache、benchmark 体系
- 项目基础：阅读并扩展轻量级 vLLM 实现，围绕 PagedAttention、KV Cache 分页管理、Prefix Caching、prefill/decode 调度和 serving benchmark 做系统化改造。

## 当前简历原文

```text
nano-vllm（轻量级大模型推理引擎）
Python, Triton, PyTorch

背景: 从零阅读并扩展轻量级 vLLM 推理框架 nano-vllm，掌握 PagedAttention、KV Cache 分页管理及 Prefix Caching 核心机制。

技术方案: 新增 LLaMA 系列模型支持，完成 DeepSeek-Coder-1.3B 权重加载与推理验证；实现 decode-first 混合调度，结合 Triton、torch.compile 与 CUDA Graph 提升 kernel 效率。

效果: 离线 Benchmark 显示系统吞吐提升约 8%，延迟下降，支持多模型适配，推理性能稳定。
```

## 已完成事实

### 推理引擎与调度

- 阅读 nano-vLLM 推理主链路，理解 LLMEngine、Scheduler、ModelRunner、BlockManager、Sequence、SamplingParams 等核心模块职责。
- 实现 mixed batch scheduling，使 scheduler 支持 prefill 与 decode 在同一 step 中混合调度。
- 明确 mixed batch 不应走 decode CUDA graph：mixed step 同时包含 prefill 和 decode，输入形状、KV 写入、attention mask、position/token 数等与纯 decode graph 捕获条件不同，强行复用 decode graph 会破坏 CUDA Graph 的静态执行假设。
- 为 Scheduler 增加正式 abort 释放接口，使取消请求能够通过 engine/scheduler 路径释放 KV block。
- LLMEngine 增加 abort_request，server 在安全点统一处理取消，避免 HTTP handler 并发修改 scheduler。

### Offline benchmark

- 重构 `bench.py` 为可复用 benchmark module，新增 `BenchmarkConfig` 和 `run_benchmark()`。
- 手动驱动离线推理循环，而非只调用 `llm.generate()`，能够记录 scheduler step 和 request 生命周期。
- 增加请求级指标：
  - latency
  - queue time
  - service latency
  - TTFT
  - service TTFT
  - TPOT
  - finish reason
  - prompt/output token 数
- 增加 step 级指标：
  - prefill/decode/mixed step 数
  - prefill/decode seq count
  - prefill/decode token count
  - step wall time
  - running request count
- 增加稳定 JSON schema，输出 `config`、`workload`、`metrics`、`steps`、`requests`。
- 实现 nearest-rank percentile，避免引入 numpy。
- 增加 warmup、CUDA synchronize step timing、CUDA memory stats、invariant check。
- 增强 `bench_sweep.py`，复用 `bench.py` 的 benchmark 函数做 num_seqs sweep，并支持失败 case 不中断整体 sweep。
- `bench_mixed.py` 现只运行 unified heterogeneous workload，不再把旧 mixed/disjoint 实现作为性能基线；历史对比必须使用 pre-Lyyca policy。

### OpenAI-compatible serving

- 新增 Sanic 版最小 OpenAI-compatible server：`serve.py`。
- 支持：
  - `GET /health`
  - `GET /v1/models`
  - `POST /v1/completions`
- 非 streaming `/v1/completions` 支持单字符串 prompt、真实 tokenizer token 数统计、OpenAI-style text completion response。
- HTTP handler 不直接调用 `llm.generate()`，所有请求进入统一 pending queue。
- 后台 generation loop 独占调用统一 schedule/run/commit/rollback 事务，维持 continuous batching。
- Scheduler 固定使用统一 request-level token allocation；旧 `--mixed-batch/--no-mixed-batch` 开关已删除。
- 增加 OpenAI-style 错误响应，覆盖非法 JSON、缺少 prompt、batch prompt、streaming 不支持阶段、max_tokens 非法、temperature 非法、队列满、超时、内部异常等场景。

### SSE streaming serving

- 为 `/v1/completions` 增加 `stream=true` SSE streaming。
- streaming 和 non-streaming 请求共用同一个 LLM、scheduler、model_runner 和全局 generation loop。
- HTTP handler 只负责解析请求、创建 state、入队、消费自己的 stream queue 并写 SSE chunk。
- token 分发不依赖执行层分组顺序，而是根据统一 step 返回的 request id 读取 `completion_token_ids` 增量。
- streaming 文本输出使用完整 decode 后的 suffix diff；如果 tokenizer 边界导致 full text 不以前缀开头，则回退新增 token decode 并记录 warning。
- 支持 `stream_options.include_usage`，默认发送 usage chunk，兼容 GuideLLM。
- engine failed 后拒绝新请求，并向已有请求传播 error/exception，避免坏状态继续服务。
- 通过 curl 和 GuideLLM 验证 streaming path，GuideLLM 能采集 TTFT、ITL、TPOT 等 streaming 指标。

### GuideLLM benchmark 体系

- 接入 GuideLLM 0.7.1，通过 OpenAI-compatible `/v1/completions` 对 nano-vLLM serving path 压测。
- 新增 `tools/export_guidellm_report.py`，以 `benchmarks.json` 为唯一权威数据源重新导出 HTML 报告。
- 新增 GuideLLM fixed HTML template，临时规避 GuideLLM 0.7.1 HTML 展示层置空数据问题，不修改 benchmark 指标。
- 新增 `tools/summarize_guidellm_report.py`，直接读取 `benchmarks.json` 输出 Markdown/CSV 汇总。
- 汇总工具按 streams 输出：
  - latency
  - TTFT
  - ITL
  - TPOT
  - output_tokens_per_s
  - total_tokens_per_s
  - p50/p90/p95/p99
- 新增 `scripts/run_guidellm_streaming_bench.sh`，固化启动 server、等待 health、运行 GuideLLM、生成 summary 的一键流程。

## 已验证数据

### 本地 RTX 3050 Laptop 4GB

环境约束：

- GPU：NVIDIA GeForce RTX 3050 Laptop，4GB 显存
- 默认 Qwen3-0.6B 权重约 2.02GB
- 适合小规模功能验证，不适合大 batch 或长上下文高并发

离线 sweep 示例：

```text
bench_sweep.py --seq-counts 8,16,32 --output-len 64

num_seqs=8   output_tokens_per_s=333.08  total_tokens_per_s=4569.46
num_seqs=16  output_tokens_per_s=471.19  total_tokens_per_s=5457.31
num_seqs=32  output_tokens_per_s=486.68  total_tokens_per_s=5302.84
```

GuideLLM streaming benchmark 示例：

```text
streams=1,2,4,8
requests=32
prompt_tokens=64
output_tokens=16
model=Qwen3-0.6B
```

结果摘要：

| streams | requests/s | output tok/s | total tok/s | latency p50 | TTFT p50 | ITL p50 | TPOT p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.61 | 25.82 | 130.69 | 0.5628s | 151.70ms | 27.18ms | 35.15ms |
| 2 | 3.08 | 49.32 | 249.68 | 0.6332s | 169.03ms | 30.84ms | 39.54ms |
| 4 | 6.32 | 101.11 | 511.88 | 0.6163s | 165.18ms | 30.04ms | 38.47ms |
| 8 | 11.21 | 179.31 | 907.75 | 0.6406s | 177.42ms | 29.78ms | 39.98ms |

serving batching 验证：

- 同一个 `generation_loop_id` 处理所有请求。
- streams=8 阶段观察到 `prefill_seq_count=8` 和 `decode_seq_count=8`。
- 说明 GuideLLM 请求进入统一后台 generation loop，能够测到 continuous batching 行为。

### 待复测数据

以下内容来自早期简历表达或开发记录，需要在更大显存平台重新验证后再写进正式简历：

- 吞吐提升约 8%。
- 延迟下降的具体比例。
- LLaMA 系列模型支持。
- DeepSeek-Coder-1.3B 权重加载与推理验证。
- Triton、torch.compile、CUDA Graph 对 kernel 效率的独立贡献。

## 简历可用表述

### 版本 A：偏推理引擎

```text
阅读并扩展轻量级 vLLM 推理引擎 nano-vLLM，围绕 PagedAttention、KV Cache 分页管理、Prefix Caching 和 prefill/decode 调度机制进行改造；实现 mixed batch scheduling，使 prefill 与 decode 请求可在同一调度 step 中执行，并补充请求取消时的 KV block 释放路径，提升 scheduler 在 serving 场景下的完整性。
```

### 版本 B：偏 benchmark 体系

```text
重构 nano-vLLM 离线 benchmark，手动驱动 scheduler、model runner 与 postprocess 推理循环，采集 request-level latency/TTFT/TPOT 与 step-level prefill/decode/mixed 调度指标；实现稳定 JSON schema、percentile 统计、warmup、CUDA synchronize timing 和 invariant check，并支持 num_seqs sweep 与 mixed/disjoint 公平对比。
```

### 版本 C：偏 serving

```text
为 nano-vLLM 实现最小 OpenAI-compatible HTTP server，支持 /health、/v1/models 与 /v1/completions；设计统一后台 generation loop，使 streaming 与 non-streaming 请求共享同一 LLM、scheduler 和 model runner，HTTP handler 仅负责入队和响应写出，从而保留 continuous batching 行为并支持 GuideLLM 压测。
```

### 版本 D：偏标准 benchmark 与工程化

```text
接入 GuideLLM 0.7.1 对 nano-vLLM serving path 进行标准化压测，支持 SSE streaming 下的 TTFT、ITL、TPOT 与吞吐统计；构建 JSON 权威数据源到 Markdown/CSV/HTML 报告的导出链路，并固化一键 benchmark 脚本，实现 benchmark 可复现与结果可解释。
```

### 版本 E：综合版三行项目描述

```text
从零阅读并扩展轻量级 vLLM 推理引擎 nano-vLLM，掌握 PagedAttention、KV Cache 分页管理、Prefix Caching 和 prefill/decode 调度机制；实现 mixed batch scheduling、请求 abort/KV 释放路径和 OpenAI-compatible serving。

重构离线 benchmark 并接入 GuideLLM 标准压测，手动驱动 scheduler/model runner/postprocess 推理循环，采集 latency、TTFT、ITL、TPOT、吞吐、prefill/decode/mixed step 等指标，形成稳定 JSON/Markdown/CSV 报告链路。

在 RTX 3050 4GB 环境完成 Qwen3-0.6B 功能与 serving 验证，GuideLLM streaming benchmark 显示 streams=8 时 output throughput 达 179 tok/s，并通过日志确认请求进入同一 generation loop 实现 continuous batching。
```

## 面试展开点

### 为什么需要 mixed batch scheduling

- 统一 scheduler 按每个 request 的 `target - num_computed_tokens` 分配 token，不维护 prefill/decode 两套状态机。
- serving 中新请求不断到来时，running-first policy 与 token budget 共同决定 TTFT；需要用在线 late-arrival workload 测量，而不是把旧 mixed 实现当 baseline。
- 同一 step 可自然包含多 token extend range 与单 token range，执行层由 `num_scheduled_tokens` 派生 heterogeneous shape。
- 当前只捕获 single-only CUDA Graph；任何含 extend range 的 step 都走 eager，尚无 graph-aware split scheduling。

### 为什么 streaming handler 不能直接调用 `llm.step()`

- 如果每个 HTTP handler 自己跑推理循环，请求之间会变成并发争抢 GPU 路径，破坏 scheduler 的全局视角。
- 这种实现虽然能返回 SSE，但测不到真实 continuous batching。
- 正确做法是 handler 只入队和消费自己的 stream queue，唯一后台 generation loop 调用统一 `execute_step()` 事务。

### 为什么通过 completion_token_ids 差分分发 token

- 执行层会把 extend/single request 重排为适合 attention kernel 的顺序，server 不能按 tensor row 位置猜测 token 归属。
- `ModelRunnerOutput.sampled_token_ids` 和 commit 都以 request id 为键；server 再从对应 `Sequence.completion_token_ids` 读取增量。
- 对每个 sequence 记录 step 前 completion 长度，commit 后用差分得到新增 token，可避免执行层重排造成错配。

### 为什么 GuideLLM HTML 不是权威数据源

- GuideLLM 0.7.1 的 HTML 展示层存在前端 hydration/fallback 置空数据的问题。
- benchmark 指标应以 `benchmarks.json` 为唯一权威来源。
- HTML 只做展示 workaround，不参与指标计算。

## 后续补强计划

- 在 A100-40GB 上复测 offline benchmark、GuideLLM streaming benchmark 和 mixed/disjoint 对比。
- 在 A800-80GB 上测试更长上下文、更大并发和更大模型，补充 KV cache 压力数据。
- 增加 server `/metrics`，暴露 pending/running/completed/failed、engine_failed、generation_loop_id 等状态。
- 降低 server step 级日志默认噪声，增加 `--log-generation-steps` 开关。
- 完善 `docs/benchmarking.md`，记录 AutoDL 按量计费场景下的环境初始化、benchmark、结果导出和关机流程。

## 风险与措辞边界

- 没有在更大显存平台复测前，不要夸大为“大规模生产部署”。
- 没有对 vLLM 官方 benchmark 做同环境对照前，不要写“超过 vLLM”。
- 没有独立 ablation 前，不要把性能提升完全归因于某一个技术点。
- 本地 RTX 3050 4GB 数据可以证明功能链路和趋势，但不适合作为最终性能背书。
