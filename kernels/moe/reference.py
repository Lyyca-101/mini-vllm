from dataclasses import dataclass
from typing import Literal

import torch


QWEN3_MOE_HIDDEN_SIZE = 2048
QWEN3_MOE_INTERMEDIATE_SIZE = 768
QWEN3_MOE_EXPERTS = 128
QWEN3_MOE_TOP_K = 8
QWEN3_MOE_HOT_EXPERTS = 13

RoutingDistribution = Literal["uniform", "skewed"]


@dataclass(frozen=True)
class MoeRouterOutput:
    router_logits: torch.Tensor
    router_weights: torch.Tensor
    expert_ids: torch.Tensor


@dataclass(frozen=True)
class RouterTopKMatch:
    set_match_rate: float
    order_match_rate: float


@dataclass(frozen=True)
class MoeWorkload:
    hidden_states: torch.Tensor
    expert_ids: torch.Tensor
    router_weights: torch.Tensor
    num_experts: int


@dataclass(frozen=True)
class DispatchedTokens:
    hidden_states: torch.Tensor
    expert_ids: torch.Tensor
    token_indices: torch.Tensor
    route_indices: torch.Tensor
    route_positions: torch.Tensor
    router_weights: torch.Tensor
    expert_offsets: torch.Tensor


@dataclass(frozen=True)
class IndexedDispatchMetadata:
    expert_ids: torch.Tensor
    token_indices: torch.Tensor
    route_indices: torch.Tensor
    route_positions: torch.Tensor
    router_weights: torch.Tensor
    expert_offsets: torch.Tensor


def moe_router_reference(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    top_k: int = QWEN3_MOE_TOP_K,
    normalize_topk: bool = True,
) -> MoeRouterOutput:
    """Run the Qwen3-MoE FP32-softmax top-k router reference."""
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must be 2-D [T, H]")
    if router_weight.ndim != 2:
        raise ValueError("router_weight must be 2-D [E, H]")
    if hidden_states.shape[1] != router_weight.shape[1]:
        raise ValueError("hidden H must match router weight H")
    if hidden_states.shape[0] == 0:
        raise ValueError("hidden_states must contain at least one token")
    if (
        not hidden_states.is_floating_point()
        or not router_weight.is_floating_point()
    ):
        raise TypeError(
            "hidden_states and router_weight must be floating point"
        )
    if hidden_states.dtype != router_weight.dtype:
        raise TypeError(
            "hidden_states and router_weight must have the same dtype"
        )
    if hidden_states.device != router_weight.device:
        raise ValueError(
            "hidden_states and router_weight must be on the same device"
        )
    num_experts = router_weight.shape[0]
    if not 0 < top_k <= num_experts:
        raise ValueError("top_k must be in [1, num_experts]")
    if not isinstance(normalize_topk, bool):
        raise TypeError("normalize_topk must be bool")

    router_logits = torch.nn.functional.linear(
        hidden_states,
        router_weight,
    )
    router_probs = torch.softmax(
        router_logits,
        dtype=torch.float32,
        dim=-1,
    )
    router_weights, expert_ids = torch.topk(
        router_probs,
        top_k,
        dim=-1,
    )
    if normalize_topk:
        router_weights = router_weights / router_weights.sum(
            dim=-1,
            keepdim=True,
        )
    router_weights = router_weights.to(router_logits.dtype)
    return MoeRouterOutput(
        router_logits=router_logits,
        router_weights=router_weights,
        expert_ids=expert_ids,
    )


def router_topk_match(
    reference_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
) -> RouterTopKMatch:
    """Measure per-token top-k set and exact-order agreement."""
    if reference_ids.ndim != 2 or candidate_ids.ndim != 2:
        raise ValueError("top-k ids must be 2-D [T, top_k]")
    if reference_ids.shape != candidate_ids.shape:
        raise ValueError(
            "reference and candidate ids must have the same shape"
        )
    if reference_ids.shape[0] == 0 or reference_ids.shape[1] == 0:
        raise ValueError("top-k ids must be non-empty")
    if reference_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("reference ids must be int32 or int64")
    if candidate_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("candidate ids must be int32 or int64")
    if reference_ids.device != candidate_ids.device:
        raise ValueError(
            "reference and candidate ids must be on the same device"
        )

    reference = reference_ids.to(torch.int64)
    candidate = candidate_ids.to(torch.int64)
    set_matches = torch.eq(
        torch.sort(reference, dim=1).values,
        torch.sort(candidate, dim=1).values,
    ).all(dim=1)
    order_matches = torch.eq(reference, candidate).all(dim=1)
    return RouterTopKMatch(
        set_match_rate=set_matches.to(torch.float32).mean().item(),
        order_match_rate=order_matches.to(torch.float32).mean().item(),
    )


def _validate_dispatch_inputs(
    hidden_states: torch.Tensor,
    expert_ids: torch.Tensor,
    router_weights: torch.Tensor,
    num_experts: int,
    validate_values: bool = True,
) -> None:
    if hidden_states.ndim != 2:
        raise ValueError(
            "hidden_states must be 2-D [T, H], "
            f"got shape {tuple(hidden_states.shape)}"
        )
    if expert_ids.ndim != 2 or router_weights.ndim != 2:
        raise ValueError(
            "expert_ids and router_weights must be 2-D [T, top_k]"
        )
    if expert_ids.shape != router_weights.shape:
        raise ValueError(
            "expert_ids and router_weights must have the same shape"
        )
    if expert_ids.shape[0] != hidden_states.shape[0]:
        raise ValueError(
            "routing token dimension must match hidden_states"
        )
    if expert_ids.shape[1] == 0:
        raise ValueError("top_k must be positive")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert_ids must be int32 or int64")
    if not router_weights.is_floating_point():
        raise TypeError("router_weights must be floating point")
    if not (
        hidden_states.device
        == expert_ids.device
        == router_weights.device
    ):
        raise ValueError("all dispatch inputs must be on the same device")
    if not validate_values:
        return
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


def expert_token_histogram(
    expert_ids: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    if expert_ids.ndim != 2:
        raise ValueError("expert_ids must be 2-D [T, top_k]")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert_ids must be int32 or int64")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    if torch.any(expert_ids < 0).item():
        raise ValueError("expert_ids contains a negative expert")
    if torch.any(expert_ids >= num_experts).item():
        raise ValueError(
            f"expert_ids contains an expert >= {num_experts}"
        )
    return torch.bincount(
        expert_ids.reshape(-1).to(torch.int64),
        minlength=num_experts,
    )


def generate_qwen3_moe_workload(
    num_tokens: int,
    routing_distribution: RoutingDistribution = "uniform",
    seed: int = 20260815,
    dtype: torch.dtype = torch.float16,
    device: torch.device | str = "cpu",
) -> MoeWorkload:
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    if routing_distribution not in ("uniform", "skewed"):
        raise ValueError(
            "routing_distribution must be 'uniform' or 'skewed'"
        )
    if dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("dtype must be float16 or bfloat16")

    resolved_device = torch.device(device)
    generator = torch.Generator(device=resolved_device)
    generator.manual_seed(seed)
    hidden_states = torch.randn(
        (num_tokens, QWEN3_MOE_HIDDEN_SIZE),
        dtype=torch.float32,
        device=resolved_device,
        generator=generator,
    ).to(dtype)

    if routing_distribution == "uniform":
        probabilities = torch.ones(
            QWEN3_MOE_EXPERTS,
            dtype=torch.float32,
            device=resolved_device,
        )
    else:
        probabilities = torch.full(
            (QWEN3_MOE_EXPERTS,),
            0.2 / (QWEN3_MOE_EXPERTS - QWEN3_MOE_HOT_EXPERTS),
            dtype=torch.float32,
            device=resolved_device,
        )
        probabilities[:QWEN3_MOE_HOT_EXPERTS] = (
            0.8 / QWEN3_MOE_HOT_EXPERTS
        )

    expert_ids = torch.multinomial(
        probabilities.expand(num_tokens, -1),
        QWEN3_MOE_TOP_K,
        replacement=False,
        generator=generator,
    ).to(torch.int32)
    router_logits = torch.randn(
        (num_tokens, QWEN3_MOE_TOP_K),
        dtype=torch.float32,
        device=resolved_device,
        generator=generator,
    )
    router_weights = torch.softmax(router_logits, dim=-1)
    return MoeWorkload(
        hidden_states=hidden_states,
        expert_ids=expert_ids,
        router_weights=router_weights,
        num_experts=QWEN3_MOE_EXPERTS,
    )


def moe_dispatch_reference(
    hidden_states: torch.Tensor,
    expert_ids: torch.Tensor,
    router_weights: torch.Tensor,
    num_experts: int,
) -> DispatchedTokens:
    """Stably group token routes by expert for a correctness baseline."""
    _validate_dispatch_inputs(
        hidden_states,
        expert_ids,
        router_weights,
        num_experts,
    )
    return _moe_dispatch_reference_unchecked(
        hidden_states,
        expert_ids,
        router_weights,
        num_experts,
    )


def _moe_dispatch_reference_unchecked(
    hidden_states: torch.Tensor,
    expert_ids: torch.Tensor,
    router_weights: torch.Tensor,
    num_experts: int,
) -> DispatchedTokens:
    """Dispatch validated inputs; intended for kernel-only benchmarking."""
    num_tokens, top_k = expert_ids.shape
    flat_expert_ids = expert_ids.reshape(-1).to(torch.int64)
    order = torch.argsort(flat_expert_ids, stable=True)

    token_indices = (
        torch.arange(
            num_tokens,
            dtype=torch.int64,
            device=hidden_states.device,
        )
        .unsqueeze(1)
        .expand(num_tokens, top_k)
        .reshape(-1)
        .index_select(0, order)
    )
    route_indices = (
        torch.arange(
            top_k,
            dtype=torch.int64,
            device=hidden_states.device,
        )
        .unsqueeze(0)
        .expand(num_tokens, top_k)
        .reshape(-1)
        .index_select(0, order)
    )
    sorted_expert_ids = flat_expert_ids.index_select(0, order)
    sorted_weights = (
        router_weights.reshape(-1).index_select(0, order)
    )
    counts = torch.bincount(
        sorted_expert_ids,
        minlength=num_experts,
    )
    expert_offsets = torch.zeros(
        num_experts + 1,
        dtype=torch.int64,
        device=hidden_states.device,
    )
    expert_offsets[1:] = torch.cumsum(counts, dim=0)
    route_positions = torch.empty(
        (num_tokens, top_k),
        dtype=torch.int64,
        device=hidden_states.device,
    )
    route_positions[token_indices, route_indices] = torch.arange(
        num_tokens * top_k,
        dtype=torch.int64,
        device=hidden_states.device,
    )

    return DispatchedTokens(
        hidden_states=hidden_states.index_select(0, token_indices),
        expert_ids=sorted_expert_ids,
        token_indices=token_indices,
        route_indices=route_indices,
        route_positions=route_positions,
        router_weights=sorted_weights,
        expert_offsets=expert_offsets,
    )


def moe_combine_reference(
    expert_outputs: torch.Tensor,
    route_positions: torch.Tensor,
    router_weights: torch.Tensor,
) -> torch.Tensor:
    """Gather top-k expert routes and combine each token in FP32."""
    if expert_outputs.ndim != 2:
        raise ValueError(
            "expert_outputs must be 2-D [assignments, H]"
        )
    if route_positions.ndim != 2 or router_weights.ndim != 2:
        raise ValueError(
            "route_positions and router_weights must be 2-D [T, top_k]"
        )
    if route_positions.shape != router_weights.shape:
        raise ValueError(
            "route_positions and router_weights must have the same shape"
        )
    if route_positions.dtype not in (torch.int32, torch.int64):
        raise TypeError("route_positions must be int32 or int64")
    if not router_weights.is_floating_point():
        raise TypeError("router_weights must be floating point")
    if not (
        expert_outputs.device
        == route_positions.device
        == router_weights.device
    ):
        raise ValueError("all combine inputs must be on the same device")

    assignments = route_positions.numel()
    if expert_outputs.shape[0] != assignments:
        raise ValueError(
            "expert_outputs rows must equal T * top_k"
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

    return _moe_combine_reference_unchecked(
        expert_outputs,
        route_positions,
        router_weights,
    )


def _moe_combine_reference_unchecked(
    expert_outputs: torch.Tensor,
    route_positions: torch.Tensor,
    router_weights: torch.Tensor,
) -> torch.Tensor:
    """Combine validated inputs; intended for kernel-only benchmarking."""

    num_tokens, top_k = route_positions.shape
    flat_positions = route_positions.reshape(-1).to(torch.int64)
    gathered = expert_outputs.index_select(0, flat_positions)
    gathered = gathered.reshape(num_tokens, top_k, -1)
    return (
        gathered.to(torch.float32)
        * router_weights.to(torch.float32).unsqueeze(2)
    ).sum(dim=1)


def _validate_grouped_gemm_inputs(
    hidden_states: torch.Tensor,
    expert_weights: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> list[int]:
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must be 2-D [assignments, K]")
    if expert_weights.ndim != 3:
        raise ValueError("expert_weights must be 3-D [experts, K, N]")
    if expert_offsets.ndim != 1:
        raise ValueError("expert_offsets must be 1-D [experts + 1]")
    if hidden_states.shape[1] != expert_weights.shape[1]:
        raise ValueError("hidden K must match expert weight K")
    if expert_offsets.numel() != expert_weights.shape[0] + 1:
        raise ValueError("expert_offsets must have experts + 1 entries")
    if expert_offsets.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert_offsets must be int32 or int64")
    if not hidden_states.is_floating_point():
        raise TypeError("hidden_states must be floating point")
    if not expert_weights.is_floating_point():
        raise TypeError("expert_weights must be floating point")
    if hidden_states.dtype != expert_weights.dtype:
        raise TypeError("hidden_states and expert_weights must have same dtype")
    if not (
        hidden_states.device
        == expert_weights.device
        == expert_offsets.device
    ):
        raise ValueError("all grouped GEMM inputs must be on the same device")

    offsets = expert_offsets.to(torch.int64).cpu().tolist()
    if offsets[0] != 0:
        raise ValueError("expert_offsets must start at zero")
    if offsets[-1] != hidden_states.shape[0]:
        raise ValueError("last expert offset must equal assignments")
    if any(end < start for start, end in zip(offsets, offsets[1:])):
        raise ValueError("expert_offsets must be nondecreasing")
    return offsets


def expert_grouped_gemm_reference(
    hidden_states: torch.Tensor,
    expert_weights: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Run one row-major GEMM per expert in stable dispatched order.

    ``expert_weights`` uses GEMM layout [E, K, N], so each group computes
    ``hidden_states[start:end] @ expert_weights[expert]``.
    """
    offsets = _validate_grouped_gemm_inputs(
        hidden_states,
        expert_weights,
        expert_offsets,
    )
    return _expert_grouped_gemm_reference_unchecked(
        hidden_states,
        expert_weights,
        offsets,
    )


def _expert_grouped_gemm_reference_unchecked(
    hidden_states: torch.Tensor,
    expert_weights: torch.Tensor,
    expert_offsets: list[int],
) -> torch.Tensor:
    """Run validated per-expert GEMMs; intended for CUDA benchmarking."""
    outputs = [
        hidden_states[expert_offsets[expert] : expert_offsets[expert + 1]]
        @ expert_weights[expert]
        for expert in range(expert_weights.shape[0])
    ]
    return torch.cat(outputs, dim=0)
