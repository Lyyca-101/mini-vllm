"""JIT loader for the SM80 CUTLASS Qwen3-MoE grouped GEMM."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from .reference import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_INTERMEDIATE_SIZE,
    _validate_grouped_gemm_inputs,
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
    return f"cutlass_moe_grouped_gemm_{torch_tag}"


def _get_module():
    global _module
    if _module is None:
        src_dir = Path(__file__).resolve().parent
        os.environ.setdefault(
            "TORCH_CUDA_ARCH_LIST", _DEFAULT_TORCH_CUDA_ARCH_LIST
        )
        opt_flag = "-O" + os.environ.get(
            "CUTLASS_MOE_GROUPED_GEMM_OPT", _DEFAULT_OPT
        )
        _module = load(
            name=_extension_name(),
            sources=[
                str(src_dir / "cutlass_grouped_gemm.cu"),
                str(src_dir / "cutlass_grouped_gemm_wrapper.cpp"),
            ],
            extra_include_paths=[_resolve_cutlass_include()],
            extra_cflags=[opt_flag, "-std=c++17"],
            extra_cuda_cflags=[opt_flag, "-std=c++17"],
            verbose=False,
        )
    return _module


def _launch_cutlass_grouped_gemm(
    hidden_states: torch.Tensor,
    expert_weights: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Launch validated tensors so event timing excludes Python checks."""
    with torch.cuda.device(hidden_states.device):
        return _get_module().grouped_gemm(
            hidden_states,
            expert_weights,
            expert_offsets,
        )


def cutlass_grouped_gemm(
    hidden_states: torch.Tensor,
    expert_weights: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Run one FP16 [M_e,2048]x[2048,768] GEMM per Qwen3 expert."""
    if not hidden_states.is_cuda:
        raise ValueError("hidden_states must be a CUDA tensor")
    _validate_grouped_gemm_inputs(
        hidden_states,
        expert_weights,
        expert_offsets,
    )
    if hidden_states.dtype != torch.float16:
        raise TypeError("CUTLASS grouped GEMM V0 requires float16 inputs")
    if expert_weights.shape[0] != QWEN3_MOE_EXPERTS:
        raise ValueError(
            f"CUTLASS grouped GEMM V0 requires {QWEN3_MOE_EXPERTS} experts"
        )
    if hidden_states.shape[1] != QWEN3_MOE_HIDDEN_SIZE:
        raise ValueError(
            f"CUTLASS grouped GEMM V0 requires K={QWEN3_MOE_HIDDEN_SIZE}"
        )
    if expert_weights.shape[2] != QWEN3_MOE_INTERMEDIATE_SIZE:
        raise ValueError(
            "CUTLASS grouped GEMM V0 requires "
            f"N={QWEN3_MOE_INTERMEDIATE_SIZE}"
        )

    return _launch_cutlass_grouped_gemm(
        hidden_states.contiguous(),
        expert_weights.contiguous(),
        expert_offsets.to(torch.int32).contiguous(),
    )


__all__ = ["cutlass_grouped_gemm"]
