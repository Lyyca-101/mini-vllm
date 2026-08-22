"""Minimal SafeTensors loader for one Qwen3-MoE GPTQ decoder layer."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open

from nanovllm.models.qwen3_moe import (
    GPTQLinearWeights,
    Qwen3MoeAttentionWeights,
    Qwen3MoeGroupedExpertWeights,
    Qwen3MoeLayerWeights,
    Qwen3MoeModelIOWeights,
)
from nanovllm.models.qwen3_moe_layer import Qwen3MoeLayerBackend
from nanovllm.utils.qwen3_moe_checkpoint import (
    Qwen3MoeCheckpointSpec,
    read_layer_tensor_metadata,
    validate_layer_tensor_metadata,
)


def _move(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return tensor.to(device=device).contiguous()


def _load_projection(
    tensors,
    prefix: str,
    device: torch.device,
) -> GPTQLinearWeights:
    return GPTQLinearWeights(
        qweight=_move(tensors.get_tensor(f"{prefix}.qweight"), device),
        qzeros=_move(tensors.get_tensor(f"{prefix}.qzeros"), device),
        scales=_move(tensors.get_tensor(f"{prefix}.scales"), device),
        g_idx=_move(tensors.get_tensor(f"{prefix}.g_idx"), device),
    )


def _load_grouped_projection(
    tensors,
    expert_prefixes: list[str],
    projection: str,
    device: torch.device,
) -> GPTQLinearWeights:
    def stack_field(field: str):
        values = [
            tensors.get_tensor(f"{prefix}.{projection}.{field}")
            for prefix in expert_prefixes
        ]
        return _move(torch.stack(values, dim=0), device)

    return GPTQLinearWeights(
        qweight=stack_field("qweight"),
        qzeros=stack_field("qzeros"),
        scales=stack_field("scales"),
        g_idx=stack_field("g_idx"),
    )


def load_qwen3_moe_layer_weights(
    model_file: str | Path,
    spec: Qwen3MoeCheckpointSpec,
    layer_index: int,
    device: str | torch.device = "cpu",
) -> Qwen3MoeLayerWeights:
    """Validate and load exactly one decoder layer into grouped structures."""
    model_file = Path(model_file)
    if not model_file.is_file():
        raise FileNotFoundError(f"SafeTensors model not found: {model_file}")
    spec.validate_supported_layout()
    actual = read_layer_tensor_metadata(model_file, layer_index)
    report = validate_layer_tensor_metadata(spec, layer_index, actual)
    if not report.ok:
        raise ValueError(
            "checkpoint layer manifest mismatch: "
            f"missing={len(report.missing)}, "
            f"unexpected={len(report.unexpected)}, "
            f"mismatched={len(report.mismatched)}"
        )

    target_device = torch.device(device)
    layer = f"model.layers.{layer_index}"
    expert_prefixes = [
        f"{layer}.mlp.experts.{expert_index}"
        for expert_index in range(spec.num_experts)
    ]
    with safe_open(str(model_file), framework="pt", device="cpu") as tensors:
        attention_prefix = f"{layer}.self_attn"
        attention = Qwen3MoeAttentionWeights(
            q_proj=_load_projection(
                tensors, f"{attention_prefix}.q_proj", target_device
            ),
            k_proj=_load_projection(
                tensors, f"{attention_prefix}.k_proj", target_device
            ),
            v_proj=_load_projection(
                tensors, f"{attention_prefix}.v_proj", target_device
            ),
            o_proj=_load_projection(
                tensors, f"{attention_prefix}.o_proj", target_device
            ),
            q_norm=_move(
                tensors.get_tensor(f"{attention_prefix}.q_norm.weight"),
                target_device,
            ),
            k_norm=_move(
                tensors.get_tensor(f"{attention_prefix}.k_norm.weight"),
                target_device,
            ),
        )
        experts = Qwen3MoeGroupedExpertWeights(
            gate_proj=_load_grouped_projection(
                tensors, expert_prefixes, "gate_proj", target_device
            ),
            up_proj=_load_grouped_projection(
                tensors, expert_prefixes, "up_proj", target_device
            ),
            down_proj=_load_grouped_projection(
                tensors, expert_prefixes, "down_proj", target_device
            ),
        )
        return Qwen3MoeLayerWeights(
            input_layernorm=_move(
                tensors.get_tensor(f"{layer}.input_layernorm.weight"),
                target_device,
            ),
            attention=attention,
            post_attention_layernorm=_move(
                tensors.get_tensor(
                    f"{layer}.post_attention_layernorm.weight"
                ),
                target_device,
            ),
            router=_move(
                tensors.get_tensor(f"{layer}.mlp.gate.weight"),
                target_device,
            ),
            experts=experts,
        )


def load_qwen3_moe_layer_from_directory(
    model_dir: str | Path,
    layer_index: int,
    device: str | torch.device = "cpu",
) -> tuple[Qwen3MoeCheckpointSpec, Qwen3MoeLayerWeights]:
    model_dir = Path(model_dir)
    spec = Qwen3MoeCheckpointSpec.from_json(model_dir / "config.json")
    weights = load_qwen3_moe_layer_weights(
        model_dir / "model.safetensors",
        spec,
        layer_index,
        device,
    )
    return spec, weights


def load_qwen3_moe_model_io_weights(
    model_file: str | Path,
    spec: Qwen3MoeCheckpointSpec,
    device: str | torch.device = "cpu",
) -> Qwen3MoeModelIOWeights:
    """Validate and load embedding, final norm, and language-model head."""
    model_file = Path(model_file)
    if not model_file.is_file():
        raise FileNotFoundError(f"SafeTensors model not found: {model_file}")

    expected = {
        "model.embed_tokens.weight": (
            (spec.vocab_size, spec.hidden_size),
            "F16",
        ),
        "model.norm.weight": ((spec.hidden_size,), "F16"),
        "lm_head.weight": (
            (spec.vocab_size, spec.hidden_size),
            "F16",
        ),
    }
    target_device = torch.device(device)
    with safe_open(str(model_file), framework="pt", device="cpu") as tensors:
        available = set(tensors.keys())
        missing = sorted(expected.keys() - available)
        if missing:
            raise ValueError(
                "checkpoint model I/O manifest mismatch: missing="
                + ", ".join(missing)
            )
        for name, (shape, dtype) in expected.items():
            tensor_slice = tensors.get_slice(name)
            actual_shape = tuple(tensor_slice.get_shape())
            actual_dtype = tensor_slice.get_dtype()
            if actual_shape != shape or actual_dtype != dtype:
                raise ValueError(
                    "checkpoint model I/O tensor mismatch: "
                    f"{name} expected shape={shape}, dtype={dtype}; "
                    f"got shape={actual_shape}, dtype={actual_dtype}"
                )

        return Qwen3MoeModelIOWeights(
            embed_tokens=_move(
                tensors.get_tensor("model.embed_tokens.weight"),
                target_device,
            ),
            final_norm=_move(
                tensors.get_tensor("model.norm.weight"),
                target_device,
            ),
            lm_head=_move(
                tensors.get_tensor("lm_head.weight"),
                target_device,
            ),
        )


def load_qwen3_moe_model_io_from_directory(
    model_dir: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[Qwen3MoeCheckpointSpec, Qwen3MoeModelIOWeights]:
    model_dir = Path(model_dir)
    spec = Qwen3MoeCheckpointSpec.from_json(model_dir / "config.json")
    weights = load_qwen3_moe_model_io_weights(
        model_dir / "model.safetensors",
        spec,
        device,
    )
    return spec, weights


def load_qwen3_moe_resident_model(
    model_dir: str | Path,
    backend: Qwen3MoeLayerBackend,
    device: str | torch.device = "cpu",
):
    """Load all target-checkpoint weights into a resident TP=1 module."""
    from nanovllm.models.qwen3_moe_resident import (
        Qwen3MoeResidentForCausalLM,
    )

    model_dir = Path(model_dir)
    spec = Qwen3MoeCheckpointSpec.from_json(model_dir / "config.json")
    spec.validate_supported_layout()
    model_file = model_dir / "model.safetensors"
    model_io = load_qwen3_moe_model_io_weights(
        model_file,
        spec,
        device,
    )

    def layer_weights():
        for layer_index in range(spec.num_hidden_layers):
            yield load_qwen3_moe_layer_weights(
                model_file,
                spec,
                layer_index,
                device,
            )

    model = Qwen3MoeResidentForCausalLM(
        spec,
        model_io,
        layer_weights(),
        backend,
    )
    model.to(device=torch.device(device))
    model.eval()
    return spec, model


__all__ = [
    "load_qwen3_moe_layer_from_directory",
    "load_qwen3_moe_layer_weights",
    "load_qwen3_moe_model_io_from_directory",
    "load_qwen3_moe_model_io_weights",
    "load_qwen3_moe_resident_model",
]
