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


def resolve_quant_gemm_backend(
    requested: str | None,
    model_type: str,
) -> str:
    """Map an unset quant GEMM request to the per-family default.

    Qwen3-MoE defaults to the shape-aware "auto" policy (validated by the
    A800 sweep in docs/kernel_notes/w4a16_auto_sweep.md); every other model
    family keeps the CUTLASS default.
    """
    if requested is not None:
        return requested
    if model_type == QWEN3_MOE_MODEL_TYPE:
        return "auto"
    return "cutlass"


def validate_runner_model_config(config: Config) -> None:
    """Validate model-family constraints before allocating GPU resources."""
    model_type = config.hf_config.model_type
    if model_type != QWEN3_MOE_MODEL_TYPE:
        return

    unsupported = []
    if config.tensor_parallel_size != 1:
        unsupported.append("tensor_parallel_size=1")
    required_backends = {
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
            Qwen3MoeCutlassBackend(
                resolve_quant_gemm_backend(config.quant_gemm_backend, model_type)
            ),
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
    "resolve_quant_gemm_backend",
    "validate_runner_model_config",
]
