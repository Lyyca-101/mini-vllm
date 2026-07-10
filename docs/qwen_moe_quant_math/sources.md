# 来源索引

本文集中维护 `docs/qwen_moe_quant_math/` 的来源。正文只按需引用来源名称，链接集中在这里。查询日期：2026-07-09。vLLM/SGLang 支持状态属于工程事实，会随版本变化，文档中的相关判断需在实现前重新确认。

## Practical Quantization in PyTorch

- Link: https://pytorch.org/blog/quantization-in-practice/
- Type: official / engineering docs
- Covers: scale、zero-point、calibration、affine/symmetric quantization、per-tensor/per-channel granularity、PTQ、QAT、dynamic/static quantization。
- Used in: `02_quantization_basics.md`
- Implementation relevance: 作为基础量化术语和 PyTorch 量化流程的主要参考；不作为 Qwen3 MoE W4A16 kernel layout 的唯一依据。

## Hugging Face Quantization overview

- Link: https://huggingface.co/docs/transformers/main/en/quantization/overview
- Type: official / engineering docs
- Covers: Transformers 量化后端总览、不同量化集成方式、模型加载流程和工程入口。
- Used in: `02_quantization_basics.md`, `03_llm_ptq_methods.md`, `07_implementation_roadmap.md`
- Implementation relevance: 用于区分量化算法、权重承载格式和 Transformers 生态中的加载路径；具体 kernel 支持需按版本复查。

## Hugging Face Quantization concepts

- Link: https://huggingface.co/docs/transformers/main/en/quantization/concept_guide
- Type: official / engineering docs
- Covers: quantization scheme、scale、zero-point、granularity、INT4 packing、PTQ/QAT、Transformers quantization workflow。
- Used in: `02_quantization_basics.md`, `03_llm_ptq_methods.md`
- Implementation relevance: 作为 Transformers 生态中基础量化概念和后端分类的参考；实现 nano-vLLM kernel 时仍需定义自己的 layout contract。

## Hugging Face bitsandbytes docs

- Link: https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes
- Type: official / engineering docs
- Covers: `Linear8bitLt`、`Linear4bit`、LLM.int8()、4-bit loading、hardware support 和 Transformers 集成方式。
- Used in: `02_quantization_basics.md`, `03_llm_ptq_methods.md`
- Implementation relevance: 作为工程入口和现有生态参考，不作为 W4A16 dequant GEMM 数学公式或 nano-vLLM kernel contract 的唯一依据。

## Hugging Face quantization blog overview

- Link: https://huggingface.co/blog/overview-quantization-transformers
- Type: official / engineering docs
- Covers: Transformers 中常见量化方法的直观总览、PTQ/QAT 区别、bitsandbytes/GPTQ/AWQ 等生态背景。
- Used in: `02_quantization_basics.md`, `03_llm_ptq_methods.md`
- Implementation relevance: 适合作为读者入门材料；具体算法数学和工程支持状态仍以论文、官方文档和实现源码为准。

## Visual Guide to Quantization

- Link: https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization
- Type: secondary / tutorial
- Covers: 直观解释量化、scale、zero-point、误差、低 bit 表示和 LLM 量化基本概念。
- Used in: `02_quantization_basics.md`
- Implementation relevance: 适合作为基础概念入门材料，不作为工程支持状态或 kernel layout 依据。

## Quantization for Neural Networks

- Link: https://leimao.github.io/article/Neural-Networks-Quantization/
- Type: secondary / tutorial
- Covers: 神经网络量化基础、定点表示、scale/zero-point、量化误差和推理计算直觉。
- Used in: `02_quantization_basics.md`
- Implementation relevance: 适合作为基础数学补充；Qwen3 MoE 的 shape 与实现约束仍以官方 config、Transformers/vLLM 源码和本目录推导为准。

## Qwen3 Technical Report

- Link: https://arxiv.org/abs/2505.09388
- Type: paper
- Covers: Qwen3 系列、dense/MoE 架构、thinking/non-thinking mode、训练和评测背景。
- Used in: `README.md`, `01_qwen3_moe_architecture.md`, `sources.md`
- Implementation relevance: 用作 Qwen3 MoE 总体背景来源；具体 shape 仍优先以 HF config 和 Transformers 实现交叉检查。

## Qwen3 官方博客

- Link: https://qwenlm.github.io/blog/qwen3/
- Type: official
- Covers: Qwen3-30B-A3B 的层数、Q/KV heads、expert 总数/激活数、上下文长度、发布说明。
- Used in: `README.md`, `01_qwen3_moe_architecture.md`
- Implementation relevance: 官方确认 Qwen3-30B-A3B 是 30B total / A3B active 的 MoE，heads 为 32/4，experts 为 128/8。

## Qwen3-30B-A3B HF config

- Link: https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json
- Type: official
- Covers: `model_type=qwen3_moe`、`hidden_size=2048`、`num_hidden_layers=48`、`num_attention_heads=32`、`num_key_value_heads=4`、`head_dim=128`、`num_experts=128`、`num_experts_per_tok=8`、`moe_intermediate_size=768`、`intermediate_size=6144`、`vocab_size=151936`。
- Used in: all docs
- Implementation relevance: 本目录 Qwen3-30B-A3B shape 的主锚点。

## Qwen3-30B-A3B Model Card

- Link: https://huggingface.co/Qwen/Qwen3-30B-A3B
- Type: official
- Covers: 模型概览、参数规模、Transformers/vLLM/SGLang 使用提示、thinking mode 使用说明。
- Used in: `README.md`, `07_implementation_roadmap.md`
- Implementation relevance: 部署入口参考；数学 shape 仍以 `config.json` 和实现源码为准。

## Qwen3-30B-A3B-Instruct-2507

- Link: https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507
- Type: official
- Covers: Qwen3-30B-A3B 后续 instruct 变体。存在性和具体 config 需实现前复查。
- Used in: `sources.md`
- Implementation relevance: 若后续以 instruct 权重验证，需要比较 config 是否仍与基础 Qwen3-30B-A3B 一致。待实测验证。

## Qwen3-30B-A3B-Thinking-2507

- Link: https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507
- Type: official
- Covers: Qwen3-30B-A3B thinking 变体。存在性和具体 config 需实现前复查。
- Used in: `sources.md`
- Implementation relevance: 用于后续端到端 smoke test 时选择模型变体；shape 不应盲目假设，需读取 config。

## Qwen3-Coder-30B-A3B-Instruct

- Link: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct
- Type: official
- Covers: Qwen3 Coder 30B-A3B 相关模型页。
- Used in: `sources.md`
- Implementation relevance: 可作为同类 A3B MoE 的扩展目标；不是本目录默认 shape 锚点。

## Transformers Qwen3 MoE configuration

- Link: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/configuration_qwen3_moe.py
- Type: implementation
- Covers: `Qwen3MoeConfig` 字段、tensor parallel/expert parallel 计划、`decoder_sparse_step`、`mlp_only_layers`、`moe_intermediate_size`。
- Used in: `01_qwen3_moe_architecture.md`, `07_implementation_roadmap.md`
- Implementation relevance: nano-vLLM 新增 config 解析和模块映射的参考。

## Transformers Qwen3 MoE modeling

- Link: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py
- Type: implementation
- Covers: `Qwen3MoeTopKRouter`、`Qwen3MoeExperts`、`Qwen3MoeSparseMoeBlock`、router top-k normalize、expert `gate_up_proj/down_proj` shape。
- Used in: `01_qwen3_moe_architecture.md`, `04_quantized_moe_math.md`, `06_validation_metrics.md`, `07_implementation_roadmap.md`
- Implementation relevance: BF16 reference 对齐的首要实现来源。

## Transformers modular Qwen3 MoE

- Link: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modular_qwen3_moe.py
- Type: implementation
- Covers: 若当前版本存在，通常是生成 `modeling_qwen3_moe.py` 的模块化源文件。
- Used in: `sources.md`
- Implementation relevance: 修改或追踪 Transformers 上游逻辑时应优先看 modular 源。若路径变化，需实现前复查。

## vLLM quantization docs

- Link: https://docs.vllm.ai/en/latest/features/quantization/
- Type: engineering docs
- Covers: vLLM 支持的 AWQ、GPTQ、FP8、INT8/W8A8、W4A16 等量化路径和硬件支持表。
- Used in: `02_quantization_basics.md`, `03_llm_ptq_methods.md`, `07_implementation_roadmap.md`
- Implementation relevance: 工程支持状态参考；查询日期 2026-07-09，具体支持需按目标 vLLM 版本复查。

## vLLM model executor models

- Link: https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/models
- Type: implementation
- Covers: vLLM 模型实现路径，包含 Qwen/Qwen3/Qwen3 MoE 相关实现时可从此目录追踪。
- Used in: `07_implementation_roadmap.md`, `sources.md`
- Implementation relevance: nano-vLLM 支持 MoE loader 和 forward 时可参考其模型抽象。具体文件名需按当前 commit 复查。

## vLLM quantization layers

- Link: https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization
- Type: implementation
- Covers: vLLM quantization method、weight loader、packed weight、scale/zero-point 处理。
- Used in: `02_quantization_basics.md`, `03_llm_ptq_methods.md`, `05_kernel_math_and_shapes.md`
- Implementation relevance: `QuantLinearW4A16` 和 checkpoint metadata 设计参考。

## vLLM fused MoE design docs

- Link: https://docs.vllm.ai/en/latest/design/fused_moe_modular_kernel.html
- Type: engineering docs
- Covers: vLLM fused MoE modular kernel 设计。链接和标题可能随 vLLM docs 改版变化。
- Used in: `05_kernel_math_and_shapes.md`, `07_implementation_roadmap.md`
- Implementation relevance: fused MoE kernel 的后续参考；本目录建议先做 BF16 reference 和 unfused/naive path。

## SGLang repository

- Link: https://github.com/sgl-project/sglang
- Type: implementation
- Covers: SGLang serving、model support、kernel 和 MoE/quantization 工程路径。
- Used in: `sources.md`
- Implementation relevance: 可对照 Qwen3 MoE serving 支持。支持状态查询日期 2026-07-09，需按目标版本复查。

## Sparsely-Gated Mixture-of-Experts

- Link: https://arxiv.org/abs/1701.06538
- Type: paper
- Covers: 稀疏门控 MoE、top-k expert、conditional computation、load balancing 背景。
- Used in: `04_quantized_moe_math.md`, `sources.md`
- Implementation relevance: 理解 top-k routing 和 expert load imbalance 的基础。

## GShard

- Link: https://arxiv.org/abs/2006.16668
- Type: paper
- Covers: 条件计算、MoE Transformer、自动 sharding、大规模 multilingual MoE。
- Used in: `04_quantized_moe_math.md`, `sources.md`
- Implementation relevance: expert sharding 和大规模 MoE 系统背景参考。

## Switch Transformer

- Link: https://arxiv.org/abs/2101.03961
- Type: paper
- Covers: top-1 router、负载均衡、简化 MoE routing、低精度训练稳定性。
- Used in: `04_quantized_moe_math.md`, `06_validation_metrics.md`
- Implementation relevance: router load balancing loss 和 expert utilization 指标参考。

## GLaM

- Link: https://arxiv.org/abs/2112.06905
- Type: paper
- Covers: 大规模稀疏激活语言模型、MoE 推理 FLOPs 与参数规模权衡。
- Used in: `sources.md`
- Implementation relevance: active params vs total params 的系统背景。

## Mixtral of Experts

- Link: https://arxiv.org/abs/2401.04088
- Type: paper
- Covers: decoder-only MoE、top-2 routing、开源 MoE 推理实践。
- Used in: `04_quantized_moe_math.md`, `sources.md`
- Implementation relevance: 类似 open-weight MoE 的工程参考，但 Qwen3-30B-A3B 使用 128 experts/top-8，shape 不同。

## DeepSeekMoE

- Link: https://arxiv.org/abs/2401.06066
- Type: paper
- Covers: expert specialization、shared/routed experts、MoE 结构设计。
- Used in: `04_quantized_moe_math.md`, `sources.md`
- Implementation relevance: 理解 expert specialization 和 expert load 不均对量化校准的影响。

## DeepSeek-V2 Technical Report

- Link: https://arxiv.org/abs/2405.04434
- Type: paper
- Covers: DeepSeek-V2 MoE、MLA、长上下文、经济推理设计。
- Used in: `sources.md`
- Implementation relevance: MoE serving 和 KV cache 压力的系统设计参考。

## DeepSeek-V3 Technical Report

- Link: https://arxiv.org/abs/2412.19437
- Type: paper
- Covers: DeepSeek-V3 MoE、auxiliary-loss-free load balancing、FP8 training、推理效率。
- Used in: `sources.md`
- Implementation relevance: MoE load balancing 和 FP8 工程方向参考；不是 Qwen3 shape 来源。

## OLMoE

- Link: https://arxiv.org/abs/2409.02060
- Type: paper
- Covers: fully open MoE、routing 分析、expert specialization、训练数据和代码开放。
- Used in: `04_quantized_moe_math.md`, `sources.md`
- Implementation relevance: routing behavior、expert utilization 和开放 MoE 分析参考。

## GPTQ

- Link: https://arxiv.org/abs/2210.17323
- Type: paper
- Covers: 基于二阶近似的 one-shot weight quantization、W3/W4 GPT 模型量化。
- Used in: `03_llm_ptq_methods.md`
- Implementation relevance: W4A16 expert weight 量化的重要候选算法。

## AWQ

- Link: https://arxiv.org/abs/2306.00978
- Type: paper
- Covers: activation-aware weight quantization、salient channels、W4A16 on-device LLM。
- Used in: `03_llm_ptq_methods.md`, `04_quantized_moe_math.md`
- Implementation relevance: Qwen3 MoE expert weight-only quantization 的重要候选算法。

## SmoothQuant

- Link: https://arxiv.org/abs/2211.10438
- Type: paper
- Covers: W8A8 LLM PTQ、activation outlier smoothing、`Y = (X/s)(sW)` 等价变换。
- Used in: `03_llm_ptq_methods.md`
- Implementation relevance: W8A8/activation quantization 的核心参考；W4A16 可借鉴 channel scaling。

## SpQR

- Link: https://arxiv.org/abs/2306.03078
- Type: paper
- Covers: sparse-quantized representation、outlier weights 高精度保留、near-lossless 3-4 bit。
- Used in: `03_llm_ptq_methods.md`
- Implementation relevance: expert outlier 处理和低 bit 质量增强参考。

## OmniQuant

- Link: https://arxiv.org/abs/2308.13137
- Type: paper
- Covers: learnable weight clipping、learnable equivalent transformation、W4A16/W4A4/W8A8。
- Used in: `03_llm_ptq_methods.md`
- Implementation relevance: 后续质量优化参考；第一版实现复杂度偏高。

## QuIP#

- Link: https://arxiv.org/abs/2402.04396
- Type: paper
- Covers: Hadamard incoherence、lattice codebooks、极低 bit weight-only quantization。
- Used in: `03_llm_ptq_methods.md`
- Implementation relevance: 极低 bit 研究参考；kernel 形态不同于普通 W4A16。

## HQQ

- Link: https://github.com/mobiusml/hqq
- Type: implementation
- Covers: Half-Quadratic Quantization 的开源实现和文档。
- Used in: `03_llm_ptq_methods.md`
- Implementation relevance: 快速 weight-only quantization baseline。原论文链接需实现前再次确认，本文对 HQQ 的具体效果标注为待实测验证。

## AQLM

- Link: https://arxiv.org/abs/2401.06118
- Type: paper
- Covers: additive quantization、多 codebook、2-3 bit 极限压缩。
- Used in: `03_llm_ptq_methods.md`
- Implementation relevance: 极低 bit/codebook kernel 参考，不是第一版 W4A16 路线。

## SqueezeLLM

- Link: https://arxiv.org/abs/2306.07629
- Type: paper
- Covers: dense-and-sparse quantization、sensitivity-based non-uniform quantization、outlier sparse correction。
- Used in: `03_llm_ptq_methods.md`
- Implementation relevance: expert outlier 和 sparse correction 的后续增强方向。

## LLM.int8()

- Link: https://arxiv.org/abs/2208.07339
- Type: paper
- Covers: vector-wise INT8 quantization、outlier feature mixed precision decomposition。
- Used in: `03_llm_ptq_methods.md`
- Implementation relevance: activation outlier 和混合精度路径参考；不是 W4A16。

## ZeroQuant

- Link: https://arxiv.org/abs/2206.01861
- Type: paper
- Covers: Transformer PTQ、INT8 weight/activation、layer-by-layer distillation、系统后端优化。
- Used in: `03_llm_ptq_methods.md`
- Implementation relevance: 系统化量化 pipeline 参考；第一版 nano-vLLM W4A16 不需要完整复现。

## FP8 / INT8 / INT4 trade-off study

- Link: https://arxiv.org/abs/2411.02355
- Type: paper
- Covers: FP8 W8A8、INT8 W8A8、INT4 W4A16 的准确率和 vLLM 性能折中。
- Used in: `03_llm_ptq_methods.md`, `05_kernel_math_and_shapes.md`
- Implementation relevance: 选择 W4A16 或 W8A8/FP8 的工程取舍参考。

## W4A16 Triton fused kernel

- Link: https://arxiv.org/abs/2402.00025
- Type: paper
- Covers: W4A16 fused dequant GEMM、SplitK、skinny GEMM 优化。
- Used in: `02_quantization_basics.md`, `05_kernel_math_and_shapes.md`
- Implementation relevance: decode/prefill 低 batch GEMM 的 kernel 设计参考。

## MoEQuant

- Link: https://arxiv.org/abs/2505.03804
- Type: paper
- Covers: MoE PTQ、Expert-Balanced Self-Sampling、Affinity-Guided Quantization、expert calibration 不均。
- Used in: `04_quantized_moe_math.md`, `06_validation_metrics.md`
- Implementation relevance: Qwen3 MoE expert-balanced calibration 的核心参考。

## AlphaQ

- Link: https://arxiv.org/abs/2606.04980
- Type: paper
- Covers: calibration-free MoE bit allocation、expert-wise mixed precision、heavy-tailed spectral metrics。
- Used in: `sources.md`
- Implementation relevance: mixed-precision expert quantization 参考；2026 新工作，需后续复核和实测。

## MoPEQ

- Link: https://arxiv.org/abs/2509.02512
- Type: paper
- Covers: mixture of mixed precision quantized experts、expert sensitivity、Hessian trace approximation。
- Used in: `sources.md`
- Implementation relevance: expert-wise mixed precision 分配参考；不是第一版统一 W4A16。

## PagedAttention

- Link: https://arxiv.org/abs/2309.06180
- Type: paper
- Covers: vLLM、paged KV cache、block table、KV cache memory management。
- Used in: `05_kernel_math_and_shapes.md`, `06_validation_metrics.md`
- Implementation relevance: nano-vLLM KV cache 和 serving 压测的基础。它是 KV cache 管理，不是 KV cache quantization。

## FlexGen

- Link: https://arxiv.org/abs/2303.06865
- Type: paper
- Covers: 单 GPU 高吞吐推理、offloading、weight/cache compression。
- Used in: `sources.md`
- Implementation relevance: 权重和 cache 在受限显存下的系统调度参考。

## KIVI

- Link: https://arxiv.org/abs/2402.02750
- Type: paper
- Covers: tuning-free asymmetric 2-bit KV cache quantization；key per-channel、value per-token。
- Used in: `05_kernel_math_and_shapes.md`, `06_validation_metrics.md`
- Implementation relevance: KV cache quantization 参考；不同于 W4A16 weight quantization。

## KVQuant

- Link: https://arxiv.org/abs/2401.18079
- Type: paper
- Covers: 低 bit KV cache quantization、pre-RoPE key quantization、non-uniform datatype、dense-and-sparse KV。
- Used in: `05_kernel_math_and_shapes.md`, `06_validation_metrics.md`
- Implementation relevance: 长上下文 KV cache 量化方向参考；实现复杂度高于权重量化。

## GEAR

- Link: https://arxiv.org/abs/2403.05527
- Type: paper
- Covers: KV cache compression，结合 quantization、low-rank approximation、sparse correction。
- Used in: `05_kernel_math_and_shapes.md`
- Implementation relevance: KV cache compression 参考；不是单纯 weight quantization。

## SnapKV

- Link: https://arxiv.org/abs/2404.14469
- Type: paper
- Covers: 根据 prompt observation window 选择重要 KV positions，减少保留 KV token。
- Used in: `sources.md`
- Implementation relevance: KV eviction/sparsification/compression 参考，不是 KV quantization。

## PyramidKV

- Link: https://arxiv.org/abs/2406.02069
- Type: paper
- Covers: 基于层级信息漏斗的动态 KV cache compression，按层分配不同 KV cache budget。
- Used in: `sources.md`
- Implementation relevance: KV token 保留策略参考，不是 weight quantization，也不是普通 INT4 KV quantization。

## TurboQuant

- Link: https://en.wikipedia.org/wiki/TurboQuant
- Type: secondary
- Covers: online vector quantization、KV cache/vector compression 的二级概览；原始论文和 Google Research 资料需实现前复查。
- Used in: `sources.md`
- Implementation relevance: 长上下文 KV compression 的后续参考；本文不把它作为 Qwen3 MoE W4A16 必需项。不确定的性能和支持说法均标注为待实测验证。
