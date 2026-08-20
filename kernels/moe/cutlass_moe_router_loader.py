"""JIT loader for the Qwen3-MoE CUTLASS Router V1."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from .reference import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    MoeRouterOutput,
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
    return f"cutlass_moe_router_v1_{torch_tag}"


def _get_module():
    global _module
    if _module is None:
        src_dir = Path(__file__).resolve().parent
        os.environ.setdefault(
            "TORCH_CUDA_ARCH_LIST",
            _DEFAULT_TORCH_CUDA_ARCH_LIST,
        )
        opt_flag = "-O" + os.environ.get(
            "CUTLASS_MOE_ROUTER_OPT",
            _DEFAULT_OPT,
        )
        _module = load(
            name=_extension_name(),
            sources=[
                str(src_dir / "cutlass_moe_router.cu"),
                str(src_dir / "cutlass_moe_router_wrapper.cpp"),
            ],
            extra_include_paths=[_resolve_cutlass_include()],
            extra_cflags=[opt_flag, "-std=c++17"],
            extra_cuda_cflags=[opt_flag, "-std=c++17"],
            verbose=False,
        )
    return _module


def _launch_cutlass_moe_router(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> MoeRouterOutput:
    """Launch validated contiguous FP16 tensors."""
    with torch.cuda.device(hidden_states.device):
        router_logits, router_weights, expert_ids = (
            _get_module().moe_router(hidden_states, router_weight)
        )
    return MoeRouterOutput(
        router_logits=router_logits,
        router_weights=router_weights,
        expert_ids=expert_ids,
    )


def _launch_cutlass_moe_router_gemm(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> torch.Tensor:
    """Launch only the validated CUTLASS Router GEMM stage."""
    with torch.cuda.device(hidden_states.device):
        return _get_module().moe_router_gemm(
            hidden_states,
            router_weight,
        )


def _launch_cutlass_moe_router_topk(
    router_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch only the validated CUDA softmax/top-k stage."""
    with torch.cuda.device(router_logits.device):
        router_weights, expert_ids = _get_module().moe_router_topk(
            router_logits,
        )
    return router_weights, expert_ids


def cutlass_moe_router(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> MoeRouterOutput:
    """Run the fixed-shape Qwen3-MoE CUTLASS Router V1."""
    if not hidden_states.is_cuda or not router_weight.is_cuda:
        raise ValueError(
            "hidden_states and router_weight must be CUDA tensors"
        )
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must be 2-D [T, 2048]")
    if router_weight.ndim != 2:
        raise ValueError("router_weight must be 2-D [128, 2048]")
    if hidden_states.shape[0] == 0:
        raise ValueError("hidden_states must contain at least one token")
    if hidden_states.shape[1] != QWEN3_MOE_HIDDEN_SIZE:
        raise ValueError(
            f"CUTLASS Router V1 requires H={QWEN3_MOE_HIDDEN_SIZE}"
        )
    if router_weight.shape != (
        QWEN3_MOE_EXPERTS,
        QWEN3_MOE_HIDDEN_SIZE,
    ):
        raise ValueError(
            "router_weight must have shape "
            f"[{QWEN3_MOE_EXPERTS}, {QWEN3_MOE_HIDDEN_SIZE}]"
        )
    if (
        hidden_states.dtype != torch.float16
        or router_weight.dtype != torch.float16
    ):
        raise TypeError("CUTLASS Router V1 requires float16 inputs")
    if hidden_states.device != router_weight.device:
        raise ValueError(
            "hidden_states and router_weight must be on the same device"
        )

    return _launch_cutlass_moe_router(
        hidden_states.contiguous(),
        router_weight.contiguous(),
    )


__all__ = ["cutlass_moe_router"]
