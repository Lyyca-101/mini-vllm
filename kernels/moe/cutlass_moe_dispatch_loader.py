"""JIT loader for the stable Qwen3-MoE CuTe dispatch pipeline."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from .reference import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_TOP_K,
    DispatchedTokens,
    IndexedDispatchMetadata,
    _validate_dispatch_inputs,
)

_DEFAULT_CUTLASS_HOME = "/root/CUTLASS"
_DEFAULT_TORCH_CUDA_ARCH_LIST = "8.0"
_DEFAULT_OPT = "3"

_module = None


def _resolve_cutlass_include() -> str:
    home = os.environ.get("CUTLASS_HOME", _DEFAULT_CUTLASS_HOME)
    include = Path(home) / "include"
    if not include.is_dir():
        raise RuntimeError(
            f"CUTLASS include directory not found at {include}. "
            "Set CUTLASS_HOME to a CUTLASS source tree."
        )
    return str(include)


def _extension_name() -> str:
    torch_tag = "".join(
        character if character.isalnum() else "_"
        for character in torch.__version__
    )
    return f"cutlass_moe_dispatch_v2_{torch_tag}"


def _get_module():
    global _module
    if _module is None:
        src_dir = Path(__file__).resolve().parent
        os.environ.setdefault(
            "TORCH_CUDA_ARCH_LIST", _DEFAULT_TORCH_CUDA_ARCH_LIST
        )
        opt_flag = "-O" + os.environ.get(
            "CUTLASS_MOE_DISPATCH_OPT", _DEFAULT_OPT
        )
        _module = load(
            name=_extension_name(),
            sources=[
                str(src_dir / "cutlass_moe_dispatch.cu"),
                str(src_dir / "cutlass_moe_dispatch_wrapper.cpp"),
            ],
            extra_include_paths=[_resolve_cutlass_include()],
            extra_cflags=[opt_flag, "-std=c++17"],
            extra_cuda_cflags=[opt_flag, "-std=c++17"],
            verbose=False,
        )
    return _module


def _launch_cutlass_moe_histogram(
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    with torch.cuda.device(expert_ids.device):
        return _get_module().histogram(expert_ids)


def _launch_cutlass_moe_prefix(
    block_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.cuda.device(block_counts.device):
        block_offsets, expert_offsets = _get_module().prefix(block_counts)
    return block_offsets, expert_offsets


def _launch_cutlass_moe_scatter(
    hidden_states: torch.Tensor,
    expert_ids: torch.Tensor,
    router_weights: torch.Tensor,
    block_offsets: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    with torch.cuda.device(hidden_states.device):
        return tuple(
            _get_module().scatter(
                hidden_states,
                expert_ids,
                router_weights,
                block_offsets,
                expert_offsets,
            )
        )


def _launch_cutlass_moe_route_metadata(
    expert_ids: torch.Tensor,
    router_weights: torch.Tensor,
    block_offsets: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    with torch.cuda.device(expert_ids.device):
        return tuple(
            _get_module().route_metadata(
                expert_ids,
                router_weights,
                block_offsets,
                expert_offsets,
            )
        )


def _launch_cutlass_moe_indexed_dispatch(
    expert_ids: torch.Tensor,
    router_weights: torch.Tensor,
) -> IndexedDispatchMetadata:
    block_counts = _launch_cutlass_moe_histogram(expert_ids)
    block_offsets, expert_offsets = _launch_cutlass_moe_prefix(block_counts)
    outputs = _launch_cutlass_moe_route_metadata(
        expert_ids,
        router_weights,
        block_offsets,
        expert_offsets,
    )
    return IndexedDispatchMetadata(*outputs, expert_offsets=expert_offsets)


def _launch_cutlass_moe_dispatch(
    hidden_states: torch.Tensor,
    expert_ids: torch.Tensor,
    router_weights: torch.Tensor,
) -> DispatchedTokens:
    block_counts = _launch_cutlass_moe_histogram(expert_ids)
    block_offsets, expert_offsets = _launch_cutlass_moe_prefix(block_counts)
    outputs = _launch_cutlass_moe_scatter(
        hidden_states,
        expert_ids,
        router_weights,
        block_offsets,
        expert_offsets,
    )
    return DispatchedTokens(*outputs, expert_offsets=expert_offsets)


def cutlass_moe_dispatch(
    hidden_states: torch.Tensor,
    expert_ids: torch.Tensor,
    router_weights: torch.Tensor,
    num_experts: int = QWEN3_MOE_EXPERTS,
) -> DispatchedTokens:
    """Stably group Qwen3-MoE token routes by expert using CuTe/CUDA."""
    if not hidden_states.is_cuda:
        raise ValueError("hidden_states must be a CUDA tensor")
    # During model capture expert IDs and weights come directly from the
    # trusted router kernel. Device-value checks use .item() and therefore
    # cannot execute while the CUDA stream is being captured.
    _validate_dispatch_inputs(
        hidden_states,
        expert_ids,
        router_weights,
        num_experts,
        validate_values=not torch.cuda.is_current_stream_capturing(),
    )
    if num_experts != QWEN3_MOE_EXPERTS:
        raise ValueError(
            f"CuTe dispatch V1 requires {QWEN3_MOE_EXPERTS} experts"
        )
    if hidden_states.dtype != torch.float16:
        raise TypeError("CuTe dispatch V1 requires float16 hidden_states")
    if hidden_states.shape[1] != QWEN3_MOE_HIDDEN_SIZE:
        raise ValueError(
            "CuTe dispatch V1 requires "
            f"hidden_size={QWEN3_MOE_HIDDEN_SIZE}"
        )
    if expert_ids.shape[1] != QWEN3_MOE_TOP_K:
        raise ValueError(
            f"CuTe dispatch V1 requires top_k={QWEN3_MOE_TOP_K}"
        )
    if router_weights.dtype not in (torch.float16, torch.float32):
        raise TypeError(
            "CuTe dispatch V1 requires float16 or float32 router_weights"
        )

    return _launch_cutlass_moe_dispatch(
        hidden_states.contiguous(),
        expert_ids.to(torch.int32).contiguous(),
        router_weights.contiguous(),
    )


def cutlass_moe_indexed_dispatch(
    expert_ids: torch.Tensor,
    router_weights: torch.Tensor,
    num_experts: int = QWEN3_MOE_EXPERTS,
) -> IndexedDispatchMetadata:
    """Build stable expert-grouped route metadata without copying hidden."""
    if not expert_ids.is_cuda or not router_weights.is_cuda:
        raise ValueError("expert_ids and router_weights must be CUDA tensors")
    if expert_ids.ndim != 2 or router_weights.ndim != 2:
        raise ValueError(
            "expert_ids and router_weights must be 2-D [T, top_k]"
        )
    if expert_ids.shape != router_weights.shape:
        raise ValueError(
            "expert_ids and router_weights must have the same shape"
        )
    if expert_ids.shape[0] == 0:
        raise ValueError("routing tensors must contain at least one token")
    if expert_ids.shape[1] != QWEN3_MOE_TOP_K:
        raise ValueError(
            f"CuTe indexed dispatch requires top_k={QWEN3_MOE_TOP_K}"
        )
    if num_experts != QWEN3_MOE_EXPERTS:
        raise ValueError(
            f"CuTe indexed dispatch requires {QWEN3_MOE_EXPERTS} experts"
        )
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert_ids must be int32 or int64")
    if router_weights.dtype not in (torch.float16, torch.float32):
        raise TypeError(
            "CuTe indexed dispatch requires float16 or float32 router_weights"
        )
    if expert_ids.device != router_weights.device:
        raise ValueError(
            "expert_ids and router_weights must be on the same device"
        )
    if torch.any(expert_ids < 0).item():
        raise ValueError("expert_ids contains a negative expert")
    if torch.any(expert_ids >= num_experts).item():
        raise ValueError(
            f"expert_ids contains an expert >= {num_experts}"
        )
    if not torch.isfinite(router_weights).all().item():
        raise ValueError("router_weights must be finite")
    if torch.any(router_weights < 0).item():
        raise ValueError("router_weights must be non-negative")
    sorted_ids = torch.sort(expert_ids.to(torch.int64), dim=1).values
    if torch.any(sorted_ids[:, 1:] == sorted_ids[:, :-1]).item():
        raise ValueError("each token must route to distinct experts")

    return _launch_cutlass_moe_indexed_dispatch(
        expert_ids.to(torch.int32).contiguous(),
        router_weights.contiguous(),
    )


__all__ = [
    "cutlass_moe_dispatch",
    "cutlass_moe_indexed_dispatch",
]
