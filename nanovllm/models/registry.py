"""Model construction and checkpoint loading for the inference runner."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from nanovllm.models.llama import LlamaForCausalLM
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.models.qwen3_moe_cutlass import Qwen3MoeCutlassBackend
from nanovllm.utils.loader import load_model
from nanovllm.utils.qwen3_moe_loader import load_qwen3_moe_resident_model

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from nanovllm.config import Config


DENSE_MODEL_REGISTRY = {
    "qwen3": Qwen3ForCausalLM,
    "llama": LlamaForCausalLM,
}
QWEN3_MOE_MODEL_TYPE = "qwen3_moe"


def validate_runner_model_config(config: Config) -> None:
    """Validate model-family constraints before allocating GPU resources."""
    model_type = config.hf_config.model_type
    if model_type != QWEN3_MOE_MODEL_TYPE:
        return

    unsupported = []
    if config.tensor_parallel_size != 1:
        unsupported.append("tensor_parallel_size=1")
    if not config.enforce_eager:
        unsupported.append("enforce_eager=True")
    required_backends = {
        "decode_attention_backend": "cutlass",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
    }
    for name, expected in required_backends.items():
        if getattr(config, name) != expected:
            unsupported.append(f'{name}="{expected}"')
    if unsupported:
        raise ValueError(
            "Qwen3-MoE runner integration currently requires "
            + ", ".join(unsupported)
        )


def load_runner_model(
    config: Config,
    hf_config: PretrainedConfig,
    device: str | torch.device = "cuda",
):
    """Construct and load one model while preserving family-specific layouts."""
    model_type = hf_config.model_type
    if model_type == QWEN3_MOE_MODEL_TYPE:
        validate_runner_model_config(config)
        _, model = load_qwen3_moe_resident_model(
            config.model,
            Qwen3MoeCutlassBackend(),
            device,
        )
        return model

    model_class = DENSE_MODEL_REGISTRY.get(model_type)
    if model_class is None:
        supported = [*DENSE_MODEL_REGISTRY, QWEN3_MOE_MODEL_TYPE]
        raise ValueError(
            f"Unsupported model_type: {model_type}. Supported: {supported}"
        )
    model = model_class(hf_config)
    load_model(model, config.model)
    return model


__all__ = [
    "DENSE_MODEL_REGISTRY",
    "QWEN3_MOE_MODEL_TYPE",
    "load_runner_model",
    "validate_runner_model_config",
]
