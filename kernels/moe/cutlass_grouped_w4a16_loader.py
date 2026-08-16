"""JIT loader for the Qwen3-MoE grouped CuTe W4A16 kernel."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from .grouped_w4a16_reference import _validate_grouped_w4a16_inputs
from .reference import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_INTERMEDIATE_SIZE,
)

_DEFAULT_CUTLASS_HOME = "/root/CUTLASS"
_DEFAULT_TORCH_CUDA_ARCH_LIST = "8.0"
_DEFAULT_OPT = "3"
_QWEN3_GROUP_SIZE = 128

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
    return f"cutlass_moe_grouped_w4a16_{torch_tag}"


def _get_module():
    global _module
    if _module is None:
        src_dir = Path(__file__).resolve().parent
        os.environ.setdefault(
            "TORCH_CUDA_ARCH_LIST", _DEFAULT_TORCH_CUDA_ARCH_LIST
        )
        opt_flag = "-O" + os.environ.get(
            "CUTLASS_MOE_GROUPED_W4A16_OPT", _DEFAULT_OPT
        )
        _module = load(
            name=_extension_name(),
            sources=[
                str(src_dir / "cutlass_grouped_w4a16.cu"),
                str(src_dir / "cutlass_grouped_w4a16_wrapper.cpp"),
            ],
            extra_include_paths=[_resolve_cutlass_include()],
            extra_cflags=[opt_flag, "-std=c++17"],
            extra_cuda_cflags=[opt_flag, "-std=c++17"],
            verbose=False,
        )
    return _module


def _launch_cutlass_grouped_w4a16(
    hidden_states: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Launch validated contiguous tensors for kernel-only benchmarking."""
    with torch.cuda.device(hidden_states.device):
        return _get_module().grouped_w4a16(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
        )


def _launch_cutlass_grouped_w4a16_down(
    hidden_states: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Launch validated contiguous down-projection tensors."""
    with torch.cuda.device(hidden_states.device):
        return _get_module().grouped_w4a16_down(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
        )


def _launch_cutlass_grouped_w4a16_predequantized(
    hidden_states: torch.Tensor,
    predequantized_weights: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Launch the same MMA path with offline FP16 [E, N, K] weights."""
    with torch.cuda.device(hidden_states.device):
        return _get_module().grouped_w4a16_predequantized(
            hidden_states,
            predequantized_weights,
            expert_offsets,
        )


def cutlass_grouped_w4a16(
    hidden_states: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Run grouped gate/up GPTQ W4A16 for dispatched Qwen3-MoE tokens."""
    if not hidden_states.is_cuda:
        raise ValueError("hidden_states must be a CUDA tensor")
    _validate_grouped_w4a16_inputs(
        hidden_states,
        qweight,
        qzeros,
        scales,
        g_idx,
        expert_offsets,
    )
    if hidden_states.dtype != torch.float16:
        raise TypeError("grouped W4A16 V2 requires float16 hidden states")
    if scales.dtype != torch.float16:
        raise TypeError("grouped W4A16 V2 requires float16 scales")

    experts, groups, output_size = scales.shape
    input_size = hidden_states.shape[1]
    if experts != QWEN3_MOE_EXPERTS:
        raise ValueError(
            f"grouped W4A16 V2 requires {QWEN3_MOE_EXPERTS} experts"
        )
    if input_size != QWEN3_MOE_HIDDEN_SIZE:
        raise ValueError(
            f"grouped W4A16 V2 requires K={QWEN3_MOE_HIDDEN_SIZE}"
        )
    if output_size != QWEN3_MOE_INTERMEDIATE_SIZE:
        raise ValueError(
            f"grouped W4A16 V2 requires N={QWEN3_MOE_INTERMEDIATE_SIZE}"
        )
    expected_groups = input_size // _QWEN3_GROUP_SIZE
    if groups != expected_groups:
        raise ValueError(
            "grouped W4A16 V2 requires group_size=128, "
            f"so G must be {expected_groups}"
        )

    canonical_g_idx = (
        torch.arange(
            input_size,
            dtype=g_idx.dtype,
            device=g_idx.device,
        )
        // _QWEN3_GROUP_SIZE
    ).expand(experts, -1)
    if not torch.equal(g_idx, canonical_g_idx):
        raise ValueError(
            "grouped W4A16 V2 requires desc_act=false canonical g_idx"
        )

    if g_idx.dtype == torch.int64:
        g_idx = g_idx.to(torch.int32)
    return _launch_cutlass_grouped_w4a16(
        hidden_states.contiguous(),
        qweight.contiguous(),
        qzeros.contiguous(),
        scales.contiguous(),
        g_idx.contiguous(),
        expert_offsets.to(torch.int32).contiguous(),
    )


def cutlass_grouped_w4a16_down(
    hidden_states: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Run grouped GPTQ W4A16 expert down projections."""
    if not hidden_states.is_cuda:
        raise ValueError("hidden_states must be a CUDA tensor")
    _validate_grouped_w4a16_inputs(
        hidden_states,
        qweight,
        qzeros,
        scales,
        g_idx,
        expert_offsets,
    )
    if hidden_states.dtype != torch.float16:
        raise TypeError(
            "grouped W4A16 down requires float16 hidden states"
        )
    if scales.dtype != torch.float16:
        raise TypeError("grouped W4A16 down requires float16 scales")

    experts, groups, output_size = scales.shape
    input_size = hidden_states.shape[1]
    if experts != QWEN3_MOE_EXPERTS:
        raise ValueError(
            f"grouped W4A16 down requires {QWEN3_MOE_EXPERTS} experts"
        )
    if input_size != QWEN3_MOE_INTERMEDIATE_SIZE:
        raise ValueError(
            "grouped W4A16 down requires "
            f"K={QWEN3_MOE_INTERMEDIATE_SIZE}"
        )
    if output_size != QWEN3_MOE_HIDDEN_SIZE:
        raise ValueError(
            f"grouped W4A16 down requires N={QWEN3_MOE_HIDDEN_SIZE}"
        )
    expected_groups = input_size // _QWEN3_GROUP_SIZE
    if groups != expected_groups:
        raise ValueError(
            "grouped W4A16 down requires group_size=128, "
            f"so G must be {expected_groups}"
        )

    canonical_g_idx = (
        torch.arange(
            input_size,
            dtype=g_idx.dtype,
            device=g_idx.device,
        )
        // _QWEN3_GROUP_SIZE
    ).expand(experts, -1)
    if not torch.equal(g_idx, canonical_g_idx):
        raise ValueError(
            "grouped W4A16 down requires desc_act=false canonical g_idx"
        )

    if g_idx.dtype == torch.int64:
        g_idx = g_idx.to(torch.int32)
    return _launch_cutlass_grouped_w4a16_down(
        hidden_states.contiguous(),
        qweight.contiguous(),
        qzeros.contiguous(),
        scales.contiguous(),
        g_idx.contiguous(),
        expert_offsets.to(torch.int32).contiguous(),
    )


__all__ = [
    "cutlass_grouped_w4a16",
    "cutlass_grouped_w4a16_down",
]
