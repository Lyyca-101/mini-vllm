"""JIT loader for the Qwen3-MoE CuTe route combine kernel."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from .reference import QWEN3_MOE_HIDDEN_SIZE, QWEN3_MOE_TOP_K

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
    return f"cutlass_moe_combine_{torch_tag}"


def _get_module():
    global _module
    if _module is None:
        src_dir = Path(__file__).resolve().parent
        os.environ.setdefault(
            "TORCH_CUDA_ARCH_LIST", _DEFAULT_TORCH_CUDA_ARCH_LIST
        )
        opt_flag = "-O" + os.environ.get(
            "CUTLASS_MOE_COMBINE_OPT", _DEFAULT_OPT
        )
        _module = load(
            name=_extension_name(),
            sources=[
                str(src_dir / "cutlass_moe_combine.cu"),
                str(src_dir / "cutlass_moe_combine_wrapper.cpp"),
            ],
            extra_include_paths=[_resolve_cutlass_include()],
            extra_cflags=[opt_flag, "-std=c++17"],
            extra_cuda_cflags=[opt_flag, "-std=c++17"],
            verbose=False,
        )
    return _module


def _launch_cutlass_moe_combine(
    expert_outputs: torch.Tensor,
    route_positions: torch.Tensor,
    router_weights: torch.Tensor,
) -> torch.Tensor:
    """Launch after validation so event timing covers only the extension."""
    with torch.cuda.device(expert_outputs.device):
        return _get_module().cutlass_moe_combine(
            expert_outputs,
            route_positions,
            router_weights,
        )


def cutlass_moe_combine(
    expert_outputs: torch.Tensor,
    route_positions: torch.Tensor,
    router_weights: torch.Tensor,
) -> torch.Tensor:
    """Combine Qwen3-MoE FP16 expert routes using FP32 accumulation."""
    if not expert_outputs.is_cuda:
        raise ValueError("expert_outputs must be a CUDA tensor")
    if expert_outputs.ndim != 2:
        raise ValueError(
            "expert_outputs must be 2-D [T * top_k, H]"
        )
    if route_positions.ndim != 2 or router_weights.ndim != 2:
        raise ValueError(
            "route_positions and router_weights must be 2-D [T, top_k]"
        )
    if route_positions.shape != router_weights.shape:
        raise ValueError(
            "route_positions and router_weights must have the same shape"
        )
    if expert_outputs.dtype != torch.float16:
        raise TypeError("expert_outputs must be float16")
    if route_positions.dtype not in (torch.int32, torch.int64):
        raise TypeError("route_positions must be int32 or int64")
    if router_weights.dtype != torch.float32:
        raise TypeError("router_weights must be float32")
    if not (
        expert_outputs.device
        == route_positions.device
        == router_weights.device
    ):
        raise ValueError("all inputs must be on the same CUDA device")

    num_tokens, top_k = route_positions.shape
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if top_k != QWEN3_MOE_TOP_K:
        raise ValueError(f"CuTe combine V0 requires top_k={QWEN3_MOE_TOP_K}")
    if expert_outputs.shape != (
        num_tokens * QWEN3_MOE_TOP_K,
        QWEN3_MOE_HIDDEN_SIZE,
    ):
        raise ValueError(
            "expert_outputs must have shape "
            f"[{num_tokens * QWEN3_MOE_TOP_K}, {QWEN3_MOE_HIDDEN_SIZE}]"
        )

    assignments = num_tokens * top_k
    # Captured model execution consumes route positions produced by dispatch.
    # The permutation/finite checks below synchronize device values to the
    # host, so capture keeps the structural checks above and trusts dispatch.
    if torch.cuda.is_current_stream_capturing():
        return _launch_cutlass_moe_combine(
            expert_outputs.contiguous(),
            route_positions.to(torch.int32).contiguous(),
            router_weights.contiguous(),
        )
    flat_positions = route_positions.reshape(-1).to(torch.int64)
    if torch.any(flat_positions < 0).item():
        raise ValueError("route_positions contains a negative position")
    if torch.any(flat_positions >= assignments).item():
        raise ValueError(
            f"route_positions contains a position >= {assignments}"
        )
    if not torch.equal(
        torch.sort(flat_positions).values,
        torch.arange(assignments, device=flat_positions.device),
    ):
        raise ValueError(
            "route_positions must be a permutation of dispatched rows"
        )
    if not torch.isfinite(router_weights).all().item():
        raise ValueError("router_weights must be finite")

    return _launch_cutlass_moe_combine(
        expert_outputs.contiguous(),
        route_positions.to(torch.int32).contiguous(),
        router_weights.contiguous(),
    )


__all__ = ["cutlass_moe_combine"]
