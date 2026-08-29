"""JIT loader for Qwen3 FP16 fused CuTe Q/K RMSNorm + RoPE V0."""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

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
    return f"cutlass_qk_norm_rope_v0_{torch_tag}"


def _get_module():
    global _module
    if _module is None:
        src_dir = Path(__file__).resolve().parent
        os.environ.setdefault(
            "TORCH_CUDA_ARCH_LIST", _DEFAULT_TORCH_CUDA_ARCH_LIST
        )
        opt_flag = "-O" + os.environ.get(
            "CUTLASS_QK_NORM_ROPE_OPT", _DEFAULT_OPT
        )
        _module = load(
            name=_extension_name(),
            sources=[
                str(src_dir / "cutlass_qk_norm_rope.cu"),
                str(src_dir / "cutlass_qk_norm_rope_wrapper.cpp"),
            ],
            extra_include_paths=[_resolve_cutlass_include()],
            extra_cflags=[opt_flag, "-std=c++17"],
            extra_cuda_cflags=[opt_flag, "-std=c++17"],
            verbose=False,
        )
    return _module


def _validate_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
) -> None:
    if not query.is_cuda or not key.is_cuda:
        raise ValueError("query and key must be CUDA tensors")
    if query.ndim != 3 or query.shape[1:] != (32, 128):
        raise ValueError("query must have shape [T, 32, 128]")
    if key.ndim != 3 or key.shape[1:] != (4, 128):
        raise ValueError("key must have shape [T, 4, 128]")
    if query.shape[0] <= 0 or query.shape[0] != key.shape[0]:
        raise ValueError("query and key must have the same positive token count")
    if query.dtype != torch.float16 or key.dtype != torch.float16:
        raise TypeError("CuTe Q/K RMSNorm + RoPE V0 requires float16 Q/K")
    if query.device != key.device:
        raise ValueError("query and key must be on the same CUDA device")
    if query.stride()[-2:] != (128, 1) or key.stride()[-2:] != (128, 1):
        raise ValueError("query and key must be contiguous within each head")
    for weight, name in (
        (query_weight, "query_weight"),
        (key_weight, "key_weight"),
    ):
        if weight.shape != (128,):
            raise ValueError(f"{name} must have shape [128]")
        if weight.dtype != torch.float16:
            raise TypeError(f"{name} must use float16")
        if not weight.is_cuda or weight.device != query.device:
            raise ValueError(f"{name} must be on the query CUDA device")
        if not weight.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if positions.shape != (query.shape[0],):
        raise ValueError("positions must be 1-D with one entry per token")
    if positions.dtype != torch.int64:
        raise TypeError("positions must use int64")
    if not positions.is_cuda or positions.device != query.device:
        raise ValueError("positions must be on the query CUDA device")
    if not positions.is_contiguous():
        raise ValueError("positions must be contiguous")
    if (
        cos_sin_cache.ndim != 3
        or cos_sin_cache.shape[0] <= 0
        or cos_sin_cache.shape[1:] != (1, 128)
    ):
        raise ValueError(
            "cos_sin_cache must have shape [max_position, 1, 128]"
        )
    if cos_sin_cache.dtype != torch.float32:
        raise TypeError("cos_sin_cache must use float32")
    if not cos_sin_cache.is_cuda or cos_sin_cache.device != query.device:
        raise ValueError("cos_sin_cache must be on the query CUDA device")
    if not cos_sin_cache.is_contiguous():
        raise ValueError("cos_sin_cache must be contiguous")
    if not torch.cuda.is_current_stream_capturing():
        # Eager calls retain value checks; replay positions are bounded by
        # scheduler/model limits. .item() would synchronize the captured
        # stream with the host, which CUDA Graph capture forbids.
        min_position, max_position = torch.aminmax(positions)
        if min_position.item() < 0:
            raise ValueError("positions must be non-negative")
        if max_position.item() >= cos_sin_cache.shape[0]:
            raise ValueError("position exceeds cos_sin_cache capacity")
    if (
        not isinstance(eps, (float, int))
        or isinstance(eps, bool)
        or not math.isfinite(float(eps))
        or eps <= 0
    ):
        raise ValueError("eps must be finite and positive")


def _launch_cutlass_qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.cuda.device(query.device):
        query_output, key_output = _get_module().cutlass_qk_norm_rope(
            query,
            key,
            query_weight,
            key_weight,
            positions,
            cos_sin_cache,
            float(eps),
        )
    return query_output, key_output


def cutlass_qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused Qwen3 Q/K RMSNorm + RoPE via CuTe CUDA V0."""
    _validate_inputs(
        query,
        key,
        query_weight,
        key_weight,
        positions,
        cos_sin_cache,
        eps,
    )
    return _launch_cutlass_qk_norm_rope(
        query,
        key,
        query_weight,
        key_weight,
        positions,
        cos_sin_cache,
        float(eps),
    )


__all__ = ["cutlass_qk_norm_rope"]
