"""JIT loader for the Qwen3-MoE grouped CuTe W4A16 kernel."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from kernels.validation_cache import run_validation_once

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


def _validate_canonical_g_idx(
    g_idx: torch.Tensor,
    input_size: int,
    experts: int,
    error_message: str,
) -> None:
    if torch.cuda.is_current_stream_capturing():
        # Model capture reuses weights already checked by eager warmup.
        # torch.equal would synchronize the captured CUDA stream with the
        # host, which CUDA Graph capture forbids.
        return

    def check_canonical(tensor: torch.Tensor) -> None:
        canonical_g_idx = (
            torch.arange(
                input_size,
                dtype=tensor.dtype,
                device=tensor.device,
            )
            // _QWEN3_GROUP_SIZE
        ).expand(experts, -1)
        if not torch.equal(tensor, canonical_g_idx):
            raise ValueError(error_message)

    # Weights are static per model; the equality's D2H sync is exactly the
    # per-call stall the eager extend profile exposed, so validate each
    # live tensor once.
    run_validation_once(
        g_idx, check_canonical, namespace="canonical_grouped"
    )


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
    return f"cutlass_moe_grouped_w4a16_v7_fused_v1_{torch_tag}"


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
                str(
                    src_dir
                    / "cutlass_grouped_w4a16_gate_up_swiglu.cu"
                ),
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


def _launch_cutlass_grouped_w4a16_indexed(
    hidden_states: torch.Tensor,
    token_indices: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Launch validated original-token hidden states with sorted indices."""
    with torch.cuda.device(hidden_states.device):
        return _get_module().grouped_w4a16_indexed(
            hidden_states,
            token_indices,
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


def _launch_cutlass_moe_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
) -> torch.Tensor:
    """Launch validated contiguous FP32 gate/up tensors."""
    with torch.cuda.device(gate.device):
        return _get_module().moe_swiglu(gate, up)


def _launch_cutlass_grouped_w4a16_gate_up_swiglu(
    hidden_states: torch.Tensor,
    gate_weights: tuple[torch.Tensor, ...],
    up_weights: tuple[torch.Tensor, ...],
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Launch validated fused gate/up + SwiGLU tensors."""
    with torch.cuda.device(hidden_states.device):
        return _get_module().grouped_w4a16_gate_up_swiglu(
            hidden_states,
            *gate_weights,
            *up_weights,
            expert_offsets,
        )


def _launch_cutlass_grouped_w4a16_gate_up_swiglu_staged(
    hidden_states: torch.Tensor,
    gate_weights: tuple[torch.Tensor, ...],
    up_weights: tuple[torch.Tensor, ...],
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Launch staged gate/up + SwiGLU with shared expert metadata."""
    with torch.cuda.device(hidden_states.device):
        return _get_module().grouped_w4a16_gate_up_swiglu_staged(
            hidden_states,
            *gate_weights,
            *up_weights,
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


def _launch_cutlass_grouped_w4a16_dense(
    hidden_states: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
) -> torch.Tensor:
    """Launch validated contiguous dense W4A16 tensors."""
    splits = dense_w4a16_split_count(
        hidden_states.shape[0], hidden_states.shape[1], qweight.shape[1]
    )
    with torch.cuda.device(hidden_states.device):
        return _get_module().grouped_w4a16_dense(
            hidden_states, qweight, qzeros, scales, g_idx, splits
        )


_DENSE_SUPPORTED_SHAPES = frozenset(
    ((2048, 4096), (2048, 512), (4096, 2048))
)

# Decode dense projections have too few column tiles to fill 108 SMs
# (kv_proj has four), so the launcher splits K across extra CTAs. The
# pairwise-unrolled mainloop needs every span tile-aligned, i.e.
# K % (splits * 256) == 0.
_DENSE_SPLIT_ENV = "CUTLASS_GROUPED_W4A16_DENSE_SPLITS"
_DENSE_M16_ENV = "CUTLASS_GROUPED_W4A16_DENSE_M16_MAX"


def _dense_block_m(m: int, n: int) -> int:
    """Mirror the kernel-side dense M-tile choice (see the .cu note).

    The 64-row tile is used only once ceil(M/64) * (N/128) reaches 48
    CTAs; CUTLASS_GROUPED_W4A16_DENSE_M16_MAX forces the legacy flat
    threshold for A/B.
    """
    override = os.environ.get(_DENSE_M16_ENV)
    if override is not None:
        return 16 if m <= int(override) else 64
    row_tiles_m64 = (m + 63) // 64
    return 16 if row_tiles_m64 * (n // 128) < 48 else 64


def dense_w4a16_split_count(m: int, k: int, n: int) -> int:
    """Pick the dense split-K factor for an [m, k] x [k, n] projection.

    Targets ~96 CTAs (filling an A800) and stops early once the projection
    already has enough column/row tiles. ``CUTLASS_GROUPED_W4A16_DENSE_SPLITS``
    forces a specific count (benchmark A/B and tests); 0 keeps the policy.
    """
    override = os.environ.get(_DENSE_SPLIT_ENV)
    if override is not None:
        parsed = int(override)
        if parsed < 0:
            raise ValueError(
                f"{_DENSE_SPLIT_ENV} must be >= 0, got {parsed}"
            )
        if parsed > 0:
            return parsed

    block_m = _dense_block_m(m, n)
    base = ((m + block_m - 1) // block_m) * (n // 128)
    if base >= 96:
        return 1
    max_splits = min(8, k // 256)
    splits = 1
    while splits * 2 <= max_splits and splits * base < 96:
        splits *= 2
    return splits


def cutlass_grouped_w4a16_dense(
    hidden_states: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
) -> torch.Tensor:
    """Run a dense (single-expert) W4A16 projection on the grouped kernel.

    Serves the Qwen3 attention projections q/kv/o with the V7 warp-tiled
    mainloop instead of the latency-bound Triton decode path.
    """
    if not hidden_states.is_cuda:
        raise ValueError("hidden_states must be a CUDA tensor")
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must be 2-D [M, K]")
    if qweight.ndim != 2 or qzeros.ndim != 2 or scales.ndim != 2:
        raise ValueError("qweight, qzeros, and scales must be 2-D")
    if g_idx.ndim != 1:
        raise ValueError("g_idx must be 1-D [K]")
    if hidden_states.dtype != torch.float16:
        raise TypeError("dense grouped W4A16 requires float16 hidden states")
    if scales.dtype != torch.float16:
        raise TypeError("dense grouped W4A16 requires float16 scales")
    if hidden_states.shape[0] == 0:
        raise ValueError("hidden_states must be non-empty")

    groups, output_size = scales.shape
    input_size = hidden_states.shape[1]
    if (input_size, output_size) not in _DENSE_SUPPORTED_SHAPES:
        raise ValueError(
            "dense grouped W4A16 supports the attention projections "
            f"{sorted(_DENSE_SUPPORTED_SHAPES)}, got "
            f"K={input_size}, N={output_size}"
        )
    if input_size % _QWEN3_GROUP_SIZE != 0:
        raise ValueError(
            f"K={input_size} must be divisible by group_size=128"
        )
    expected_groups = input_size // _QWEN3_GROUP_SIZE
    if groups != expected_groups:
        raise ValueError(
            "dense grouped W4A16 requires group_size=128, "
            f"so G must be {expected_groups}"
        )
    if qweight.shape != (input_size // 8, output_size):
        raise ValueError(
            f"qweight must have shape {(input_size // 8, output_size)}"
        )
    if qzeros.shape != (groups, output_size // 8):
        raise ValueError(
            f"qzeros must have shape {(groups, output_size // 8)}"
        )
    if g_idx.numel() != input_size:
        raise ValueError(
            f"g_idx must have K={input_size} entries"
        )

    if not torch.cuda.is_current_stream_capturing():
        def check_dense_canonical(tensor: torch.Tensor) -> None:
            canonical_g_idx = (
                torch.arange(
                    input_size,
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                // _QWEN3_GROUP_SIZE
            )
            if not torch.equal(tensor, canonical_g_idx):
                raise ValueError(
                    "dense grouped W4A16 requires "
                    "desc_act=false canonical g_idx"
                )

        run_validation_once(
            g_idx, check_dense_canonical, namespace="canonical_dense"
        )

    if g_idx.dtype == torch.int64:
        g_idx = g_idx.to(torch.int32)
    return _launch_cutlass_grouped_w4a16_dense(
        hidden_states.contiguous(),
        qweight.contiguous(),
        qzeros.contiguous(),
        scales.contiguous(),
        g_idx.contiguous(),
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
        validate_values=not torch.cuda.is_current_stream_capturing(),
        require_offsets=False,
    )
    if hidden_states.dtype != torch.float16:
        raise TypeError("grouped W4A16 V3 requires float16 hidden states")
    if scales.dtype != torch.float16:
        raise TypeError("grouped W4A16 V3 requires float16 scales")

    experts, groups, output_size = scales.shape
    input_size = hidden_states.shape[1]
    if experts != QWEN3_MOE_EXPERTS:
        raise ValueError(
            f"grouped W4A16 V3 requires {QWEN3_MOE_EXPERTS} experts"
        )
    if input_size != QWEN3_MOE_HIDDEN_SIZE:
        raise ValueError(
            f"grouped W4A16 V3 requires K={QWEN3_MOE_HIDDEN_SIZE}"
        )
    if output_size != QWEN3_MOE_INTERMEDIATE_SIZE:
        raise ValueError(
            f"grouped W4A16 V3 requires N={QWEN3_MOE_INTERMEDIATE_SIZE}"
        )
    expected_groups = input_size // _QWEN3_GROUP_SIZE
    if groups != expected_groups:
        raise ValueError(
            "grouped W4A16 V3 requires group_size=128, "
            f"so G must be {expected_groups}"
        )

    _validate_canonical_g_idx(
        g_idx, input_size, experts,
        "grouped W4A16 V3 requires desc_act=false canonical g_idx",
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


def cutlass_grouped_w4a16_indexed(
    hidden_states: torch.Tensor,
    token_indices: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Run gate/up W4A16 by indexing original token hidden states."""
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must be 2-D [T, K]")
    if token_indices.ndim != 1:
        raise ValueError("token_indices must be 1-D [assignments]")
    if token_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("token_indices must be int32 or int64")
    if not hidden_states.is_cuda or not token_indices.is_cuda:
        raise ValueError(
            "hidden_states and token_indices must be CUDA tensors"
        )
    if hidden_states.device != token_indices.device:
        raise ValueError(
            "hidden_states and token_indices must be on the same device"
        )
    assignments = token_indices.numel()
    if hidden_states.shape[0] == 0 or assignments == 0:
        raise ValueError("tokens and assignments must be positive")
    if torch.any(token_indices < 0).item():
        raise ValueError("token_indices contains a negative token")
    if torch.any(token_indices >= hidden_states.shape[0]).item():
        raise ValueError("token_indices contains an out-of-range token")

    # Reuse the packed-layout validator with a zero-allocation shape-only view.
    validation_hidden = hidden_states[:1].expand(assignments, -1)
    _validate_grouped_w4a16_inputs(
        validation_hidden,
        qweight,
        qzeros,
        scales,
        g_idx,
        expert_offsets,
        validate_values=not torch.cuda.is_current_stream_capturing(),
        require_offsets=False,
    )
    if hidden_states.dtype != torch.float16:
        raise TypeError(
            "indexed grouped W4A16 requires float16 hidden states"
        )
    if scales.dtype != torch.float16:
        raise TypeError("indexed grouped W4A16 requires float16 scales")

    experts, groups, output_size = scales.shape
    input_size = hidden_states.shape[1]
    if experts != QWEN3_MOE_EXPERTS:
        raise ValueError(
            f"indexed grouped W4A16 requires {QWEN3_MOE_EXPERTS} experts"
        )
    if input_size != QWEN3_MOE_HIDDEN_SIZE:
        raise ValueError(
            f"indexed grouped W4A16 requires K={QWEN3_MOE_HIDDEN_SIZE}"
        )
    if output_size != QWEN3_MOE_INTERMEDIATE_SIZE:
        raise ValueError(
            "indexed grouped W4A16 requires "
            f"N={QWEN3_MOE_INTERMEDIATE_SIZE}"
        )
    expected_groups = input_size // _QWEN3_GROUP_SIZE
    if groups != expected_groups:
        raise ValueError(
            "indexed grouped W4A16 requires group_size=128, "
            f"so G must be {expected_groups}"
        )

    _validate_canonical_g_idx(
        g_idx, input_size, experts,
        "indexed grouped W4A16 requires desc_act=false canonical g_idx",
    )

    if g_idx.dtype == torch.int64:
        g_idx = g_idx.to(torch.int32)
    return _launch_cutlass_grouped_w4a16_indexed(
        hidden_states.contiguous(),
        token_indices.to(torch.int32).contiguous(),
        qweight.contiguous(),
        qzeros.contiguous(),
        scales.contiguous(),
        g_idx.contiguous(),
        expert_offsets.to(torch.int32).contiguous(),
    )



def cutlass_grouped_w4a16_gate_up_swiglu(
    hidden_states: torch.Tensor,
    gate_weights: tuple[torch.Tensor, ...],
    up_weights: tuple[torch.Tensor, ...],
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Run fused grouped gate/up W4A16 and SwiGLU for Qwen3-MoE."""
    if not hidden_states.is_cuda:
        raise ValueError("hidden_states must be a CUDA tensor")
    if hidden_states.dtype != torch.float16:
        raise TypeError(
            "fused gate/up SwiGLU requires float16 hidden states"
        )
    if hidden_states.ndim != 2 or (
        hidden_states.shape[1] != QWEN3_MOE_HIDDEN_SIZE
    ):
        raise ValueError(
            "fused gate/up SwiGLU requires hidden shape [assignments, 2048]"
        )

    normalized_weights = []
    for name, weights in (
        ("gate_weights", gate_weights),
        ("up_weights", up_weights),
    ):
        if len(weights) != 4:
            raise ValueError(
                f"{name} must contain qweight, qzeros, scales, and g_idx"
            )
        qweight, qzeros, scales, g_idx = weights
        _validate_grouped_w4a16_inputs(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
            validate_values=not torch.cuda.is_current_stream_capturing(),
            require_offsets=False,
        )
        if scales.dtype != torch.float16:
            raise TypeError(
                f"{name} requires float16 scales"
            )
        _validate_canonical_g_idx(
            g_idx, QWEN3_MOE_HIDDEN_SIZE, QWEN3_MOE_EXPERTS,
            "fused gate/up SwiGLU requires "
            "desc_act=false canonical g_idx",
        )
        normalized_weights.append(
            (
                qweight.contiguous(),
                qzeros.contiguous(),
                scales.contiguous(),
                g_idx.to(torch.int32).contiguous(),
            )
        )

    return _launch_cutlass_grouped_w4a16_gate_up_swiglu(
        hidden_states.contiguous(),
        normalized_weights[0],
        normalized_weights[1],
        expert_offsets.to(torch.int32).contiguous(),
    )


def cutlass_grouped_w4a16_gate_up_swiglu_staged(
    hidden_states: torch.Tensor,
    gate_weights: tuple[torch.Tensor, ...],
    up_weights: tuple[torch.Tensor, ...],
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Run gate/up + SwiGLU on the V7 grouped kernels, staged.

    Both projections share one expert-metadata build (identical shapes and
    offsets), replacing the per-projection metadata kernel the separate-call
    path pays twice per layer.
    """
    if not hidden_states.is_cuda:
        raise ValueError("hidden_states must be a CUDA tensor")
    if hidden_states.dtype != torch.float16:
        raise TypeError(
            "staged gate/up SwiGLU requires float16 hidden states"
        )
    if hidden_states.ndim != 2 or (
        hidden_states.shape[1] != QWEN3_MOE_HIDDEN_SIZE
    ):
        raise ValueError(
            "staged gate/up SwiGLU requires hidden shape [assignments, 2048]"
        )

    normalized_weights = []
    for name, weights in (
        ("gate_weights", gate_weights),
        ("up_weights", up_weights),
    ):
        if len(weights) != 4:
            raise ValueError(
                f"{name} must contain qweight, qzeros, scales, and g_idx"
            )
        qweight, qzeros, scales, g_idx = weights
        _validate_grouped_w4a16_inputs(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
            validate_values=not torch.cuda.is_current_stream_capturing(),
            require_offsets=False,
        )
        if scales.dtype != torch.float16:
            raise TypeError(f"{name} requires float16 scales")
        _validate_canonical_g_idx(
            g_idx, QWEN3_MOE_HIDDEN_SIZE, QWEN3_MOE_EXPERTS,
            "staged gate/up SwiGLU requires "
            "desc_act=false canonical g_idx",
        )
        normalized_weights.append(
            (
                qweight.contiguous(),
                qzeros.contiguous(),
                scales.contiguous(),
                g_idx.to(torch.int32).contiguous(),
            )
        )

    return _launch_cutlass_grouped_w4a16_gate_up_swiglu_staged(
        hidden_states.contiguous(),
        normalized_weights[0],
        normalized_weights[1],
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
        validate_values=not torch.cuda.is_current_stream_capturing(),
        require_offsets=False,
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

    _validate_canonical_g_idx(
        g_idx, input_size, experts,
        "grouped W4A16 down requires desc_act=false canonical g_idx",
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


def cutlass_moe_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
) -> torch.Tensor:
    """Apply SwiGLU to FP32 gate/up outputs and return FP16."""
    if not gate.is_cuda or not up.is_cuda:
        raise ValueError("gate and up must be CUDA tensors")
    if gate.ndim != 2 or up.ndim != 2:
        raise ValueError("gate and up must be 2-D [assignments, 768]")
    if gate.shape != up.shape:
        raise ValueError("gate and up must have the same shape")
    if gate.shape[1] != QWEN3_MOE_INTERMEDIATE_SIZE:
        raise ValueError(
            "SwiGLU requires gate/up N="
            f"{QWEN3_MOE_INTERMEDIATE_SIZE}"
        )
    if gate.dtype != torch.float32 or up.dtype != torch.float32:
        raise TypeError("gate and up must be float32")
    if gate.device != up.device:
        raise ValueError("gate and up must be on the same CUDA device")
    if gate.numel() == 0:
        raise ValueError("gate and up must be non-empty")
    return _launch_cutlass_moe_swiglu(
        gate.contiguous(),
        up.contiguous(),
    )



def _launch_cutlass_grouped_w4a16_expert_fused(
    hidden_states: torch.Tensor,
    gate_weights: tuple[torch.Tensor, ...],
    up_weights: tuple[torch.Tensor, ...],
    down_weights: tuple[torch.Tensor, ...],
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Launch fused gate/up+SwiGLU followed by the grouped down GEMM."""
    intermediate = _launch_cutlass_grouped_w4a16_gate_up_swiglu(
        hidden_states,
        gate_weights,
        up_weights,
        expert_offsets,
    )
    return _launch_cutlass_grouped_w4a16_down(
        intermediate,
        *down_weights,
        expert_offsets,
    )


def _launch_cutlass_grouped_w4a16_expert(
    hidden_states: torch.Tensor,
    gate_weights: tuple[torch.Tensor, ...],
    up_weights: tuple[torch.Tensor, ...],
    down_weights: tuple[torch.Tensor, ...],
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Launch the four-stage grouped expert compute path."""
    gate = _launch_cutlass_grouped_w4a16(
        hidden_states,
        *gate_weights,
        expert_offsets,
    )
    up = _launch_cutlass_grouped_w4a16(
        hidden_states,
        *up_weights,
        expert_offsets,
    )
    intermediate = _launch_cutlass_moe_swiglu(gate, up)
    return _launch_cutlass_grouped_w4a16_down(
        intermediate,
        *down_weights,
        expert_offsets,
    )


def cutlass_grouped_w4a16_expert(
    hidden_states: torch.Tensor,
    gate_weights: tuple[torch.Tensor, ...],
    up_weights: tuple[torch.Tensor, ...],
    down_weights: tuple[torch.Tensor, ...],
    expert_offsets: torch.Tensor,
) -> torch.Tensor:
    """Run gate/up, SwiGLU, and down for grouped Qwen3-MoE tokens.

    The gate/up pair runs through the staged entry (one shared metadata
    build); down keeps its own because its tile shape differs.
    """
    for name, weights in (
        ("gate_weights", gate_weights),
        ("up_weights", up_weights),
        ("down_weights", down_weights),
    ):
        if len(weights) != 4:
            raise ValueError(
                f"{name} must contain qweight, qzeros, scales, and g_idx"
            )

    intermediate = cutlass_grouped_w4a16_gate_up_swiglu_staged(
        hidden_states,
        gate_weights,
        up_weights,
        expert_offsets,
    )
    return cutlass_grouped_w4a16_down(
        intermediate,
        *down_weights,
        expert_offsets,
    )


__all__ = [
    "cutlass_grouped_w4a16",
    "cutlass_grouped_w4a16_dense",
    "cutlass_grouped_w4a16_down",
    "cutlass_grouped_w4a16_expert",
    "cutlass_grouped_w4a16_gate_up_swiglu",
    "cutlass_grouped_w4a16_gate_up_swiglu_staged",
    "cutlass_grouped_w4a16_indexed",
    "cutlass_moe_swiglu",
]
