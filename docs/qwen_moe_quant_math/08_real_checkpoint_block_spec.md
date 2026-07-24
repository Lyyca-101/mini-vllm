# Qwen3-30B-A3B-GPTQ-Int4 真实 Checkpoint 单层规格

## 目的

本文记录从本地真实 checkpoint 文件头得到的事实，固定单个 Qwen3 MoE Decoder Block 的算子图、逻辑权重 shape 与 GPTQ 物理存储 shape。这里不加载约 16 GiB 的 tensor payload，也不把模型卡中的理论参数当成 checkpoint 事实。

检查入口：

```bash
/usr/bin/python3 scripts/inspect_qwen3_gptq_checkpoint.py \
  --model /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --layer 0 \
  --expert 0 \
  --json-out /tmp/qwen3_layer0_manifest.json
```

## Checkpoint 事实

实际检查时间：2026-07-18。

| 项目 | 实际值 |
| --- | ---: |
| architecture | `Qwen3MoeForCausalLM` |
| model type | `qwen3_moe` |
| hidden size | 2048 |
| decoder layers | 48 |
| query heads | 32 |
| KV heads | 4 |
| head dim | 128 |
| experts per layer | 128 |
| active experts per token | 8 |
| expert intermediate size | 768 |
| checkpoint tensors | 74,739 |
| tensor storage | 15.76 GiB |
| layer 0 tensors | 1,557 |
| layer 0 tensor storage | 311.52 MiB |

量化配置在 `config.json` 与 `quantize_config.json` 中一致：

```text
quant_method = gptq
checkpoint_format = gptq
bits = 4
group_size = 128
sym = true
desc_act = false
static_groups = false
```

## 单个 Decoder Block 算子图

令 token 数为 `M`，hidden size 为 `H=2048`：

```text
hidden_states [M, 2048]
  │
  ├─ input RMSNorm
  │
  ├─ GPTQ q_proj: [M, 2048] × [2048, 4096]
  ├─ GPTQ k_proj: [M, 2048] × [2048,  512]
  ├─ GPTQ v_proj: [M, 2048] × [2048,  512]
  │
  ├─ q_norm / k_norm
  ├─ RoPE
  ├─ GQA attention: 32 Q heads / 4 KV heads / head_dim 128
  ├─ GPTQ o_proj: [M, 4096] × [4096, 2048]
  ├─ residual add
  │
  ├─ post-attention RMSNorm
  ├─ FP16 router: [M, 2048] × [2048, 128]
  ├─ softmax + top-k(8) + normalization
  ├─ token dispatch to 128 experts
  │    └─ 对每个被选 expert e:
  │       ├─ GPTQ gate_proj: [M_e, 2048] × [2048, 768]
  │       ├─ GPTQ up_proj:   [M_e, 2048] × [2048, 768]
  │       ├─ SiLU(gate) * up
  │       └─ GPTQ down_proj: [M_e,  768] × [768, 2048]
  │
  ├─ router-weighted combine
  └─ residual add → [M, 2048]
```

`M_e` 是运行时路由到 expert `e` 的 token 数，满足：

```text
sum(M_e) = M * 8
```

它通常不均匀，因此 expert GEMM 不是一个固定 batch 的普通 GEMM 问题。

## Layer 0 非 Expert 权重

| 模块 | checkpoint dtype | checkpoint shape/形式 |
| --- | --- | --- |
| input RMSNorm | FP16 | `[2048]` |
| q norm / k norm | FP16 | `[128]` / `[128]` |
| q/k/v/o projection | GPTQ | `qweight/qzeros/scales/g_idx` |
| router gate | FP16 | `[128, 2048]` |
| post-attention RMSNorm | FP16 | `[2048]` |

Embedding 与 LM head 没有量化：二者均为 FP16 `[151936, 2048]`，各占 593.50 MiB。

## GPTQ 物理布局

下表使用 GEMM 视角的逻辑矩阵 `B[K,N]`。对应的 PyTorch Linear 权重 shape 是 `[N,K]`。

| Linear | `B[K,N]` | `qweight` I32 | `qzeros` I32 | `scales` FP16 | `g_idx` I32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| q_proj | `[2048,4096]` | `[256,4096]` | `[16,512]` | `[16,4096]` | `[2048]` |
| k_proj | `[2048,512]` | `[256,512]` | `[16,64]` | `[16,512]` | `[2048]` |
| v_proj | `[2048,512]` | `[256,512]` | `[16,64]` | `[16,512]` | `[2048]` |
| o_proj | `[4096,2048]` | `[512,2048]` | `[32,256]` | `[32,2048]` | `[4096]` |
| expert gate_proj | `[2048,768]` | `[256,768]` | `[16,96]` | `[16,768]` | `[2048]` |
| expert up_proj | `[2048,768]` | `[256,768]` | `[16,96]` | `[16,768]` | `[2048]` |
| expert down_proj | `[768,2048]` | `[96,2048]` | `[6,256]` | `[6,2048]` | `[768]` |

真实 checkpoint 为每个 expert 分别保存 `gate_proj` 与 `up_proj`；运行时可以在 loader 或 kernel layout 中融合，但不能假装 checkpoint 已经是 fused `gate_up_proj`。

对于 4-bit GPTQ：

```text
pack_factor = 32 / bits = 8
num_groups = ceil(K / group_size)

qweight.shape = [ceil(K / 8), N]
qzeros.shape  = [num_groups, ceil(N / 8)]
scales.shape  = [num_groups, N]
g_idx.shape   = [K]
```

脚本已对 attention 四个 Linear 和 expert 0 的三个 Linear 验证上述关系，全部为 `status=ok`。

## GPTQ bit 与 zero-point 语义

2026-07-20 对真实 tensor payload 和本地 vLLM 实现进行了交叉验证：

- `qweight` 的一个 `int32` 沿 K 维按低位到高位依次存放 8 个 INT4 code，解包位移为 `0, 4, ..., 28`。
- `qzeros` 的一个 `int32` 沿 N 维以相同顺序存放 8 个 4-bit raw zero code。
- 本地 vLLM 的 GPTQ 转换逻辑会对 raw zero code 执行 `+1`，再交给 WNA16 kernel；这不是可忽略的实现细节。
- layer 0 `q_proj`、layer 0 expert 0 `down_proj`、layer 47 `q_proj` 的 `qzeros` 均只包含 packed value `0x77777777`，即每个 raw zero code 都是 7。
- 上述张量的 `g_idx` 均严格等于 `arange(K) // 128`，与 `desc_act=false`、连续 group 布局一致。

因此，这个 checkpoint 的 PyTorch 数值 reference 应使用：

```text
group[k] = g_idx[k]
zero[k,n] = raw_zero[group[k],n] + 1
W_hat[k,n] = (q_code[k,n] - zero[k,n]) * scale[group[k],n]
```

本 checkpoint 中 `raw_zero=7`，所以数学 zero-point 为 8，INT4 code `0..15` 对应量化整数 `-8..7`。`+1` 后不要再做 `& 0xF`；一般 GPTQ 数据中的 raw code 15 应解码为数学 zero-point 16，而不是回绕为 0。

## 当前实现边界

| 节点 | 第一版实现选择 | 原因 |
| --- | --- | --- |
| RMSNorm / RoPE | 复用 mini-vLLM | 已有实现，先建立整网正确性 |
| attention | 复用 FlashAttention baseline | 当前目标先跑通 MoE + GPTQ 整网 |
| router/top-k | PyTorch reference | 保留清晰的路由语义与对照输出 |
| GPTQ Linear | PyTorch unpack/dequant reference → CUDA/Triton | 整网 attention 与 experts 的共同缺口 |
| dispatch/combine | naive PyTorch → Triton/CUDA | correctness 稳定后再优化动态路由 |
| expert compute | per-expert reference → grouped GEMM | 需要先测量 `M_e` 分布和 launch 开销 |

## 学习检查点 1：由项目作者完成

不要直接复制公式答案。根据上面的真实 shape，手工回答：

1. `q_proj.qweight=[256,4096]` 为什么对应逻辑 GEMM 权重 `B=[2048,4096]`？
2. `q_proj.scales=[16,4096]` 中的 `16` 从哪里来？一个 scale group 覆盖哪些权重？
3. `q_proj.qzeros=[16,512]` 为什么第二维不是 `4096`？
4. expert `down_proj` 的 `qweight=[96,2048]`、`scales=[6,2048]` 分别如何由 `K=768` 推导？
5. 为什么 router `[128,2048]` 保持 FP16，而 expert projection 使用 GPTQ？这对 kernel 划分意味着什么？

完成这五题后，下一步读取一个小的 GPTQ tensor slice，亲手实现 INT4 unpack/dequant PyTorch reference。

## 学习检查点 2：完整反量化 reference

把已经分别验证的 `qweight` 解包、`qzeros` 解包和 group-wise 索引组装成：

```python
dequantize_gptq_reference(qweight, qzeros, scales, g_idx) -> weight[K, N]
```

要求保持中间张量语义清晰，并检查：

1. `q_codes.shape == [K, N]`。
2. `raw_zeros.shape == scales.shape == [G, N]`。
3. `zeros = raw_zeros + 1`，且这一步不做 4-bit 回绕。
4. `zeros[g_idx]` 与 `scales[g_idx]` 都扩展为 `[K, N]`。
5. 反量化运算在 FP32 中进行，最终返回 `[K, N]`。
6. 至少构造一个 `raw_zero=15` 的小测试，证明 `+1` 得到 16，而不是 0。

## 验证边界

- 已完成：真实配置、SafeTensors header、层/专家数量、dtype、shape、storage bytes、GPTQ shape 关系、nibble 顺序、zero-point `+1` 约定和 `g_idx` 布局。
- 尚未完成：完整数值反量化 reference、合成测试、与 GPU 上成熟 GPTQ GEMM 的输出对齐。
- 当前数据来自本机指定 checkpoint；换 checkpoint 后必须重新运行检查脚本，不能沿用本页数值。
