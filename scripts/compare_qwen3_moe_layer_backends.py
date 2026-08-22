"""Compare reference and CUTLASS backends for one Qwen3-MoE layer."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.models.qwen3_moe_cutlass import Qwen3MoeCutlassBackend
from nanovllm.models.qwen3_moe_layer import Qwen3MoeDecoderLayer
from nanovllm.models.qwen3_moe_reference import Qwen3MoeReferenceBackend
from nanovllm.utils.qwen3_moe_loader import (
    load_qwen3_moe_layer_from_directory,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare one Qwen3-MoE GPTQ layer stage by stage."
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--layer-index", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--atol", type=float, default=0.2)
    parser.add_argument("--rtol", type=float, default=0.1)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def float_stages(outputs):
    return {
        "norm.input_normalized": outputs.input_normalized,
        "attention.query": outputs.attention.query,
        "attention.key": outputs.attention.key,
        "attention.value": outputs.attention.value,
        "attention.context": outputs.attention.context,
        "attention.output": outputs.attention.output,
        "residual.attention": outputs.attention_residual,
        "norm.post_attention_normalized": (
            outputs.post_attention_normalized
        ),
        "moe.router_logits": outputs.moe.router_logits,
        "moe.router_weights": outputs.moe.router_weights,
        "moe.expert_outputs": outputs.moe.expert_outputs,
        "moe.output": outputs.moe.output,
        "block.output": outputs.block_output,
    }


def compare_float_stages(reference, candidate, atol, rtol):
    results = {}
    reference_stages = float_stages(reference)
    candidate_stages = float_stages(candidate)
    for name, expected in reference_stages.items():
        actual = candidate_stages[name]
        error = (actual.float() - expected.float()).abs()
        results[name] = {
            "shape": list(expected.shape),
            "reference_dtype": str(expected.dtype).removeprefix("torch."),
            "candidate_dtype": str(actual.dtype).removeprefix("torch."),
            "max_abs_error": error.max().item(),
            "mean_abs_error": error.mean().item(),
            "allclose": bool(
                torch.allclose(actual, expected, atol=atol, rtol=rtol)
            ),
        }
    return results


def main(argv=None):
    args = parse_args(argv)
    if args.tokens <= 0:
        print("error: --tokens must be positive", file=sys.stderr)
        return 2
    if (
        not math.isfinite(args.atol)
        or args.atol < 0
        or not math.isfinite(args.rtol)
        or args.rtol < 0
    ):
        print("error: tolerances must be finite and non-negative", file=sys.stderr)
        return 2
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        print("error: CUTLASS comparison requires a CUDA device", file=sys.stderr)
        return 2

    try:
        spec, weights = load_qwen3_moe_layer_from_directory(
            args.model_dir,
            args.layer_index,
            device,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    generator = torch.Generator(device=device).manual_seed(args.seed)
    hidden_states = torch.randn(
        (args.tokens, spec.hidden_size),
        dtype=torch.float32,
        device=device,
        generator=generator,
    ).to(torch.float16)
    positions = torch.arange(args.tokens, dtype=torch.int64, device=device)
    rotary = get_rope(
        spec.head_dim,
        spec.head_dim,
        spec.max_position_embeddings,
        spec.rope_theta,
    ).to(device)
    reference_layer = Qwen3MoeDecoderLayer(
        spec,
        weights,
        Qwen3MoeReferenceBackend(),
        eps=spec.rms_norm_eps,
    )
    cutlass_layer = Qwen3MoeDecoderLayer(
        spec,
        weights,
        Qwen3MoeCutlassBackend(),
        eps=spec.rms_norm_eps,
    )
    with torch.inference_mode():
        reference = reference_layer(
            hidden_states, positions, rotary.cos_sin_cache
        )
        candidate = cutlass_layer(
            hidden_states, positions, rotary.cos_sin_cache
        )
        torch.cuda.synchronize(device)

    stages = compare_float_stages(
        reference,
        candidate,
        args.atol,
        args.rtol,
    )
    expert_ids_equal = torch.equal(
        reference.moe.expert_ids,
        candidate.moe.expert_ids.to(reference.moe.expert_ids.dtype),
    )
    expert_offsets_equal = torch.equal(
        reference.moe.expert_offsets,
        candidate.moe.expert_offsets.to(
            reference.moe.expert_offsets.dtype
        ),
    )
    passed = (
        all(stage["allclose"] for stage in stages.values())
        and expert_ids_equal
        and expert_offsets_equal
    )
    payload = {
        "schema_version": 1,
        "reference": "qwen3_moe_layer_reference",
        "candidate": "qwen3_moe_layer_cutlass_composed_v0",
        "attention_core": "pytorch_causal_gqa_prefill",
        "model_dir": str(args.model_dir),
        "layer_index": args.layer_index,
        "tokens": args.tokens,
        "device": torch.cuda.get_device_name(device),
        "seed": args.seed,
        "atol": args.atol,
        "rtol": args.rtol,
        "expert_ids_equal": expert_ids_equal,
        "expert_offsets_equal": expert_offsets_equal,
        "stages": stages,
        "passed": passed,
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    print(serialized)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
