"""Run one Qwen3-MoE GPTQ layer and save reference stage tensors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.models.qwen3_moe_layer import Qwen3MoeDecoderLayer
from nanovllm.models.qwen3_moe_reference import Qwen3MoeReferenceBackend
from nanovllm.utils.qwen3_moe_loader import (
    load_qwen3_moe_layer_from_directory,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run and save one Qwen3-MoE GPTQ reference layer."
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--layer-index", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--stage-out", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args(argv)


def _cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().cpu().contiguous()


def stage_tensor_dict(hidden_states, positions, outputs):
    return {
        "input.hidden_states": _cpu(hidden_states),
        "input.positions": _cpu(positions),
        "norm.input_normalized": _cpu(outputs.input_normalized),
        "attention.query": _cpu(outputs.attention.query),
        "attention.key": _cpu(outputs.attention.key),
        "attention.value": _cpu(outputs.attention.value),
        "attention.context": _cpu(outputs.attention.context),
        "attention.output": _cpu(outputs.attention.output),
        "residual.attention": _cpu(outputs.attention_residual),
        "norm.post_attention_normalized": _cpu(
            outputs.post_attention_normalized
        ),
        "moe.router_logits": _cpu(outputs.moe.router_logits),
        "moe.router_weights": _cpu(outputs.moe.router_weights),
        "moe.expert_ids": _cpu(outputs.moe.expert_ids),
        "moe.expert_offsets": _cpu(outputs.moe.expert_offsets),
        "moe.expert_outputs": _cpu(outputs.moe.expert_outputs),
        "moe.output": _cpu(outputs.moe.output),
        "block.output": _cpu(outputs.block_output),
    }


def build_summary(args, spec, tensors):
    return {
        "schema_version": 1,
        "implementation": "qwen3_moe_layer_reference",
        "model_dir": str(args.model_dir),
        "layer_index": args.layer_index,
        "tokens": args.tokens,
        "device": args.device,
        "seed": args.seed,
        "stage_out": str(args.stage_out),
        "shape": {
            "hidden_size": spec.hidden_size,
            "num_attention_heads": spec.num_attention_heads,
            "num_key_value_heads": spec.num_key_value_heads,
            "head_dim": spec.head_dim,
            "num_experts": spec.num_experts,
            "top_k": spec.num_experts_per_tok,
            "moe_intermediate_size": spec.moe_intermediate_size,
        },
        "stages": {
            name: {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "finite": (
                    bool(torch.isfinite(tensor).all().item())
                    if tensor.is_floating_point()
                    else None
                ),
            }
            for name, tensor in tensors.items()
        },
    }


def main(argv=None):
    args = parse_args(argv)
    if args.tokens <= 0:
        print("error: --tokens must be positive", file=sys.stderr)
        return 2
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("error: CUDA device requested but CUDA is unavailable", file=sys.stderr)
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
    layer = Qwen3MoeDecoderLayer(
        spec,
        weights,
        Qwen3MoeReferenceBackend(),
        eps=spec.rms_norm_eps,
    )
    with torch.inference_mode():
        outputs = layer(hidden_states, positions, rotary.cos_sin_cache)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    tensors = stage_tensor_dict(hidden_states, positions, outputs)
    args.stage_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, args.stage_out)
    summary = build_summary(args, spec, tensors)
    serialized = json.dumps(summary, indent=2, sort_keys=True)
    print(serialized)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(serialized + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
