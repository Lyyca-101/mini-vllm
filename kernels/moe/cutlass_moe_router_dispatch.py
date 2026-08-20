"""Joint Qwen3-MoE CUTLASS Router V1 and CuTe dispatch V1 path."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .cutlass_moe_dispatch_loader import _launch_cutlass_moe_dispatch
from .cutlass_moe_router_loader import (
    _launch_cutlass_moe_router,
    cutlass_moe_router,
)
from .reference import DispatchedTokens, MoeRouterOutput


@dataclass(frozen=True)
class MoeRouterDispatchOutput:
    router: MoeRouterOutput
    dispatched: DispatchedTokens


def _launch_cutlass_moe_router_dispatch(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> MoeRouterDispatchOutput:
    """Launch validated contiguous FP16 tensors without host synchronization."""
    router = _launch_cutlass_moe_router(
        hidden_states,
        router_weight,
    )
    dispatched = _launch_cutlass_moe_dispatch(
        hidden_states,
        router.expert_ids,
        router.router_weights,
    )
    return MoeRouterDispatchOutput(
        router=router,
        dispatched=dispatched,
    )


def cutlass_moe_router_dispatch(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> MoeRouterDispatchOutput:
    """Run Router V1 and stable dispatch V1 without weight conversion."""
    contiguous_hidden = hidden_states.contiguous()
    router = cutlass_moe_router(
        contiguous_hidden,
        router_weight,
    )
    dispatched = _launch_cutlass_moe_dispatch(
        contiguous_hidden,
        router.expert_ids,
        router.router_weights,
    )
    return MoeRouterDispatchOutput(
        router=router,
        dispatched=dispatched,
    )


__all__ = [
    "MoeRouterDispatchOutput",
    "cutlass_moe_router_dispatch",
]
