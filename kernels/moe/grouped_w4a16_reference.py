"""Correctness reference for expert-grouped legacy GPTQ W4A16 GEMM."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from kernels.validation_cache import run_validation_once
from kernels.quant_gemm.gptq_reference import dequantize_gptq_reference


def _validate_grouped_w4a16_inputs(
    hidden_states: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
    expert_offsets: torch.Tensor,
    validate_values: bool = True,
    require_offsets: bool = True,
) -> list[int]:
    """Validate grouped W4A16 operand contracts.

    ``require_offsets=False`` skips the expert-offsets host sync for launch
    paths that never consume the offsets list: the offsets are the engine's
    own dispatch output (unit-tested separately), and the per-consumer D2H
    sync showed up as pipeline stalls in the eager extend profile. The
    g_idx group-range scan stays but is memoized per live tensor.
    """
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must be 2-D [assignments, K]")
    if qweight.ndim != 3 or qzeros.ndim != 3 or scales.ndim != 3:
        raise ValueError("qweight, qzeros, and scales must be 3-D expert tensors")
    if g_idx.ndim != 2:
        raise ValueError("g_idx must be 2-D [experts, K]")
    if expert_offsets.ndim != 1:
        raise ValueError("expert_offsets must be 1-D [experts + 1]")
    if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
        raise TypeError("qweight and qzeros must be int32")
    if scales.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("scales must be floating point")
    if g_idx.dtype not in (torch.int32, torch.int64):
        raise TypeError("g_idx must be int32 or int64")
    if expert_offsets.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert_offsets must be int32 or int64")
    if hidden_states.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("hidden_states must be float16 or bfloat16")
    if not (
        hidden_states.device
        == qweight.device
        == qzeros.device
        == scales.device
        == g_idx.device
        == expert_offsets.device
    ):
        raise ValueError("all grouped W4A16 inputs must be on the same device")

    experts, groups, output_size = scales.shape
    input_size = g_idx.shape[1]
    if g_idx.shape[0] != experts:
        raise ValueError("g_idx expert dimension must match scales")
    if hidden_states.shape[1] != input_size:
        raise ValueError("hidden K must match g_idx K")
    if input_size % 8 != 0 or output_size % 8 != 0:
        raise ValueError("K and N must be divisible by 8")
    if qweight.shape != (experts, input_size // 8, output_size):
        raise ValueError("qweight must have shape [E, K/8, N]")
    if qzeros.shape != (experts, groups, output_size // 8):
        raise ValueError("qzeros must have shape [E, G, N/8]")
    if expert_offsets.numel() != experts + 1:
        raise ValueError("expert_offsets must have experts + 1 entries")
    if not validate_values:
        return []

    offsets: list[int] = []
    if require_offsets:
        offsets = expert_offsets.to(torch.int64).cpu().tolist()
        if offsets[0] != 0:
            raise ValueError("expert_offsets must start at zero")
        if offsets[-1] != hidden_states.shape[0]:
            raise ValueError("last expert offset must equal assignments")
        if any(end < start for start, end in zip(offsets, offsets[1:])):
            raise ValueError("expert_offsets must be nondecreasing")

    def check_g_idx_range(tensor: torch.Tensor) -> None:
        if torch.any(tensor < 0).item() or torch.any(
            tensor >= groups
        ).item():
            raise ValueError("g_idx contains an out-of-range group")

    run_validation_once(g_idx, check_g_idx_range, namespace="g_idx_range")
    return offsets


def grouped_w4a16_reference(
    hidden_states: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Run per-expert GPTQ dequantization and return an FP32 output."""
    offsets = _validate_grouped_w4a16_inputs(
        hidden_states,
        qweight,
        qzeros,
        scales,
        g_idx,
        expert_offsets,
    )
    return _grouped_w4a16_reference_unchecked(
        hidden_states,
        qweight,
        qzeros,
        scales,
        g_idx,
        offsets,
    )


def _grouped_w4a16_reference_unchecked(
    hidden_states: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
    expert_offsets: list[int],
) -> torch.Tensor:
    """Run validated per-expert dequant GEMMs for benchmarking."""
    outputs = []
    for expert in range(qweight.shape[0]):
        start, end = expert_offsets[expert : expert + 2]
        if start == end:
            outputs.append(
                torch.empty(
                    (0, scales.shape[2]),
                    dtype=torch.float32,
                    device=hidden_states.device,
                )
            )
            continue
        weight = dequantize_gptq_reference(
            qweight[expert],
            qzeros[expert],
            scales[expert],
            g_idx[expert],
        )
        outputs.append(hidden_states[start:end].float() @ weight)
    return torch.cat(outputs, dim=0)


def _grouped_w4a16_expert_reference_unchecked(
    hidden_states: torch.Tensor,
    gate_weights: tuple[torch.Tensor, ...],
    up_weights: tuple[torch.Tensor, ...],
    down_weights: tuple[torch.Tensor, ...],
    expert_offsets: list[int],
) -> torch.Tensor:
    """Run the validated full expert MLP with an FP16 intermediate."""
    gate = _grouped_w4a16_reference_unchecked(
        hidden_states,
        *gate_weights,
        expert_offsets,
    )
    up = _grouped_w4a16_reference_unchecked(
        hidden_states,
        *up_weights,
        expert_offsets,
    )
    intermediate = (F.silu(gate) * up).to(torch.float16)
    return _grouped_w4a16_reference_unchecked(
        intermediate,
        *down_weights,
        expert_offsets,
    )


def grouped_w4a16_expert_reference(
    hidden_states: torch.Tensor,
    gate_weights: tuple[torch.Tensor, ...],
    up_weights: tuple[torch.Tensor, ...],
    down_weights: tuple[torch.Tensor, ...],
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Run a correctness-first Qwen3-MoE expert MLP reference."""
    for name, weights in (
        ("gate_weights", gate_weights),
        ("up_weights", up_weights),
        ("down_weights", down_weights),
    ):
        if len(weights) != 4:
            raise ValueError(
                f"{name} must contain qweight, qzeros, scales, and g_idx"
            )

    offsets = _validate_grouped_w4a16_inputs(
        hidden_states,
        *gate_weights,
        expert_offsets,
    )
    _validate_grouped_w4a16_inputs(
        hidden_states,
        *up_weights,
        expert_offsets,
    )
    intermediate_shape = (
        hidden_states.shape[0],
        gate_weights[2].shape[2],
    )
    intermediate = torch.empty(
        intermediate_shape,
        dtype=torch.float16,
        device=hidden_states.device,
    )
    _validate_grouped_w4a16_inputs(
        intermediate,
        *down_weights,
        expert_offsets,
    )
    return _grouped_w4a16_expert_reference_unchecked(
        hidden_states,
        gate_weights,
        up_weights,
        down_weights,
        offsets,
    )


__all__ = [
    "grouped_w4a16_expert_reference",
    "grouped_w4a16_reference",
]
