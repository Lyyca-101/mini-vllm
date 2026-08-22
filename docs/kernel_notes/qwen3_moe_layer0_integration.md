# Qwen3-30B-A3B GPTQ layer-0 integration

## Scope

This stage connects the existing kernel experiments into one independently
runnable Qwen3-MoE decoder layer. It intentionally stops at layer 0: no model
embedding, LM head, scheduler, KV-cache lifecycle, or 48-layer generation path
is included yet.

The implementation keeps these concerns separate:

- `qwen3_moe_checkpoint.py`: config and SafeTensors header contracts.
- `qwen3_moe_loader.py`: one-layer tensor loading and expert stacking.
- `qwen3_moe.py`: typed weight containers only.
- `qwen3_moe_layer.py`: backend-neutral decoder-layer composition.
- `qwen3_moe_reference.py`: readable correctness implementation.
- `qwen3_moe_cutlass.py`: adapters for existing CUDA/CUTLASS kernels.
- `inspect_qwen3_moe_checkpoint.py`: manifest CLI.
- `run_qwen3_moe_layer_reference.py`: reference artifact runner.
- `compare_qwen3_moe_layer_backends.py`: stage-by-stage comparison CLI.

The layer order is:

```text
RMSNorm
  -> Q/K/V W4A16
  -> Q/K RMSNorm + RoPE
  -> causal GQA attention
  -> O W4A16
  -> residual + RMSNorm
  -> router
  -> dispatch
  -> grouped W4A16 experts
  -> weighted combine
  -> residual
```

## Checkpoint contract

Checkpoint:
`/opt/models/Qwen3-30B-A3B-GPTQ-Int4/model.safetensors`

Layer 0 contains 1557 tensors:

- 1536 expert GPTQ tensors: 128 experts x 3 projections x 4 fields.
- 16 attention GPTQ tensors: Q/K/V/O x 4 fields.
- 2 decoder RMSNorm weights.
- 2 Q/K RMSNorm weights.
- 1 FP16 router weight.

The generated manifest found 1557 expected and 1557 actual tensors, with no
missing, unexpected, dtype-mismatched, or shape-mismatched entries. The
structured result is
`docs/kernel_notes/results/qwen3_moe_layer0_manifest.json`.

Command:

```bash
/root/miniconda3/bin/python -B \
  scripts/inspect_qwen3_moe_checkpoint.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --layer-index 0 \
  --json-out docs/kernel_notes/results/qwen3_moe_layer0_manifest.json
```

## Reference artifact

The reference runner saves 17 named tensors, including input normalization,
Q/K/V, attention context and output, both residual boundaries, router logits,
top-k ids/weights, expert offsets and outputs, combined MoE output, and final
block output. The T=1 artifact is 120 KiB and all floating-point tensors are
finite.

```bash
/root/miniconda3/bin/python -B \
  scripts/run_qwen3_moe_layer_reference.py \
  /opt/models/Qwen3-30B-A3B-GPTQ-Int4 \
  --layer-index 0 --tokens 1 --device cuda:0 \
  --stage-out \
  docs/kernel_notes/results/qwen3_moe_layer0_reference_t1.pt \
  --summary-json \
  docs/kernel_notes/results/qwen3_moe_layer0_reference_t1.json
```

## CUTLASS composition boundary

The CUTLASS backend uses the existing implementations for:

- input and residual-add RMSNorm;
- Q/K/V/O GPTQ W4A16 projections;
- Q/K RMSNorm + RoPE;
- MoE router, dispatch, grouped expert W4A16, and combine.

The attention core is still the shared PyTorch causal-GQA prefill reference.
The existing custom attention implementation is decode-only and requires a
paged KV cache, block table, and context lengths; fabricating those inputs in
this prefill-style layer runner would blur the component boundary. Decode
integration remains a later engine-level step.

The explicit dtype boundaries match the current CUDA contracts:

- W4A16 accumulates to FP32 and projection outputs are rounded to FP16 before
  the next model stage.
- Grouped expert down projection is FP32 and is rounded to FP16 before the
  combine kernel.
- Combine accumulates router-weighted routes and returns FP16.

## Accuracy

Hardware: NVIDIA A800 80GB PCIe. Both comparisons use the same checkpoint
weights, random input seed, positions, RoPE cache, layer order, and PyTorch
causal-GQA attention core. Acceptance uses `atol=0.2`, `rtol=0.1`, while the
raw maximum and mean absolute errors are retained for every stage.

| Case | top-k ids | expert offsets | block max error | expert max error | Result |
| --- | --- | --- | ---: | ---: | --- |
| T=1 | exact | exact | 0.001953125 | 0.000085503 | pass |
| T=8 | exact | exact | 0.001953125 | 0.000085562 | pass |

For T=8, the largest Q/K-stage difference is `0.03125` on key after fused
Q/K normalization and RoPE. The attention output maximum error is
`0.0001220703125`, router weights differ by at most `0.00006103515625`, and
all 13 floating-point comparison stages pass.

Raw results:

- `docs/kernel_notes/results/qwen3_moe_layer0_cutlass_compare_t1.json`
- `docs/kernel_notes/results/qwen3_moe_layer0_cutlass_compare_t8.json`

## Next boundary

Before constructing 48 layers, add a multi-layer weight owner that can load and
release layers deliberately, then compare the composed layer output against an
official Transformers/vLLM layer oracle. Only after that external oracle agrees
should the project add embeddings, LM head, KV-cache state, and short-text
generation. This prevents a locally shared reference assumption from being
silently repeated across all 48 layers.
