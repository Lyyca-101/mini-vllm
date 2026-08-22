"""Run a streamed range of Qwen3-MoE GPTQ decoder layers."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.models.qwen3_moe_cutlass import Qwen3MoeCutlassBackend
from nanovllm.models.qwen3_moe_layer import Qwen3MoeDecoderLayer
from nanovllm.models.qwen3_moe_reference import Qwen3MoeReferenceBackend
from nanovllm.models.qwen3_moe_stack import Qwen3MoeDecoderStack
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec
from nanovllm.utils.qwen3_moe_loader import load_qwen3_moe_layer_weights


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run consecutive Qwen3-MoE GPTQ layers while loading one layer "
            "at a time."
        )
    )
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--start-layer", type=int, default=0)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument(
        "--backend",
        choices=("cutlass", "reference"),
        default="cutlass",
    )
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260921)
    parser.add_argument("--stage-out", type=Path)
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args(argv)


def _cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().cpu().contiguous()


def _stage_tensors(hidden_states, outputs):
    return {
        "input.hidden_states": _cpu(hidden_states),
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


def _tensor_summary(tensor: torch.Tensor):
    summary = {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
    }
    if tensor.is_floating_point():
        values = tensor.float()
        summary.update(
            finite=bool(torch.isfinite(values).all().item()),
            max_abs=float(values.abs().max().item()),
            mean=float(values.mean().item()),
        )
    return summary


def main(argv=None):
    args = parse_args(argv)
    if args.tokens <= 0:
        print("error: --tokens must be positive", file=sys.stderr)
        return 2
    if args.num_layers <= 0:
        print("error: --num-layers must be positive", file=sys.stderr)
        return 2

    config_path = args.model_dir / "config.json"
    model_file = args.model_dir / "model.safetensors"
    try:
        spec = Qwen3MoeCheckpointSpec.from_json(config_path)
        spec.validate_supported_layout()
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    stop_layer = args.start_layer + args.num_layers
    if args.start_layer < 0 or stop_layer > spec.num_hidden_layers:
        print(
            "error: requested layer range must be within "
            f"[0, {spec.num_hidden_layers})",
            file=sys.stderr,
        )
        return 2

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("error: CUDA device requested but CUDA is unavailable", file=sys.stderr)
        return 2
    if args.backend == "cutlass" and device.type != "cuda":
        print("error: CUTLASS backend requires a CUDA device", file=sys.stderr)
        return 2

    backend = (
        Qwen3MoeCutlassBackend()
        if args.backend == "cutlass"
        else Qwen3MoeReferenceBackend()
    )
    load_latency_ms = {}

    def layer_factory(layer_index):
        started = time.perf_counter()
        weights = load_qwen3_moe_layer_weights(
            model_file,
            spec,
            layer_index,
            device,
        )
        load_latency_ms[str(layer_index)] = (
            time.perf_counter() - started
        ) * 1000
        return Qwen3MoeDecoderLayer(
            spec,
            weights,
            backend,
            eps=spec.rms_norm_eps,
        )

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

    captured = {}
    layer_summaries = {}

    def observer(layer_index, layer_input, outputs):
        tensors = _stage_tensors(layer_input, outputs)
        layer_summaries[str(layer_index)] = {
            name: _tensor_summary(tensor)
            for name, tensor in tensors.items()
        }
        if args.stage_out is not None:
            captured[f"layers.{layer_index}"] = tensors

    stack = Qwen3MoeDecoderStack(
        spec,
        range(args.start_layer, stop_layer),
        layer_factory,
    )
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            output = stack(
                hidden_states,
                positions,
                rotary.cos_sin_cache,
                observer,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    elapsed_ms = (time.perf_counter() - started) * 1000

    if args.stage_out is not None:
        args.stage_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(captured, args.stage_out)

    payload = {
        "schema_version": 1,
        "implementation": f"qwen3_moe_layer_stack_{args.backend}",
        "attention_core": "pytorch_causal_gqa_prefill",
        "model_dir": str(args.model_dir),
        "start_layer": args.start_layer,
        "num_layers": args.num_layers,
        "tokens": args.tokens,
        "device": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else str(device)
        ),
        "seed": args.seed,
        "stage_out": str(args.stage_out) if args.stage_out else None,
        "load_latency_ms": load_latency_ms,
        "elapsed_ms_including_load": elapsed_ms,
        "output": _tensor_summary(_cpu(output)),
        "layers": layer_summaries,
        "passed": bool(torch.isfinite(output).all().item()),
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    print(serialized)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(serialized + "\n")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
