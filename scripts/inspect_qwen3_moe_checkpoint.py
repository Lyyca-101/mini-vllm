"""Inspect and validate one Qwen3-MoE GPTQ checkpoint layer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nanovllm.utils.qwen3_moe_checkpoint import (
    Qwen3MoeCheckpointSpec,
    expected_layer_tensor_bindings,
    operator_tensor_counts,
    read_layer_tensor_metadata,
    validate_layer_tensor_metadata,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Validate a Qwen3-MoE GPTQ layer and summarize its "
            "tensor-to-operator mapping."
        )
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--layer-index", type=int, default=0)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--include-tensors",
        action="store_true",
        help="Include every exact tensor binding in the JSON output.",
    )
    return parser.parse_args(argv)


def inspect_layer(model_dir: Path, layer_index: int, include_tensors: bool):
    config_path = model_dir / "config.json"
    model_path = model_dir / "model.safetensors"
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {config_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"SafeTensors model not found: {model_path}")

    spec = Qwen3MoeCheckpointSpec.from_json(config_path)
    bindings = expected_layer_tensor_bindings(spec, layer_index)
    actual = read_layer_tensor_metadata(model_path, layer_index)
    report = validate_layer_tensor_metadata(spec, layer_index, actual)
    payload = {
        "schema_version": 1,
        "model_dir": str(model_dir),
        "model_file": str(model_path),
        "layer_index": layer_index,
        "checkpoint_spec": {
            "hidden_size": spec.hidden_size,
            "num_attention_heads": spec.num_attention_heads,
            "num_key_value_heads": spec.num_key_value_heads,
            "head_dim": spec.head_dim,
            "num_experts": spec.num_experts,
            "num_experts_per_tok": spec.num_experts_per_tok,
            "moe_intermediate_size": spec.moe_intermediate_size,
            "num_hidden_layers": spec.num_hidden_layers,
            "max_position_embeddings": spec.max_position_embeddings,
            "rope_theta": spec.rope_theta,
            "rms_norm_eps": spec.rms_norm_eps,
            "norm_topk_prob": spec.norm_topk_prob,
            "attention_bias": spec.attention_bias,
            "group_size": spec.group_size,
            "bits": spec.bits,
            "desc_act": spec.desc_act,
            "torch_dtype": spec.torch_dtype,
        },
        "operator_tensor_counts": operator_tensor_counts(bindings),
        "validation": report.to_dict(),
    }
    if include_tensors:
        payload["tensor_bindings"] = [
            {
                "tensor_name": binding.tensor_name,
                "operator": binding.operator,
                "role": binding.role,
                "shape": binding.shape,
                "dtype": binding.dtype,
                "expert_index": binding.expert_index,
            }
            for binding in bindings
        ]
    return payload


def main(argv=None):
    args = parse_args(argv)
    try:
        payload = inspect_layer(
            args.model_dir,
            args.layer_index,
            args.include_tensors,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    serialized = json.dumps(payload, indent=2, sort_keys=True)
    print(serialized)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n")
    return 0 if payload["validation"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
